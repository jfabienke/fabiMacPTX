"""Offline-only checks for newly supported entries in the pinned corpus."""
import argparse
import json
from pathlib import Path
import re
import struct
import tempfile

import bicubic
import bindless
import bitonic
import convolution
import cooperative
import dct
import denoise
import device_vectors
import execution_cases
import control_cases
import fourier
import image_math
import optical
import monte_carlo
import nbody
import eigen
import jacobi
import grid_barrier
import marching
import conjugate
import dxtc
import tensor_gemm
import quasirandom
import newton
import pricing
import print_cases
import recursive_filter
import texture_cases
import video_cases
import volume
import warp_buckets
from fixture_runner import FixtureFailure, FixtureRunner


def cases():
    yield "_Z15simpleMPIKernelPfS_", ["a","z"], {"a":[0,0x3f800000,0x40800000,0x41100000]}, [0,0x3f800000,0x40000000,0x40400000]
    for suffix in ("std","cuda"):
        for stem, initial, expected in (
                ("increment", [0]*10, [1]*10),
                ("max", [0xffffffff]*10, list(range(10))),
                ("cas", [0]*10, [1]*10)):
            symbol=f"{stem}_atomic_{suffix}"
            yield f"_Z{len(symbol)}{symbol}Pi", ["z"], {"z":initial}, expected
    yield "_Z16increment_atomicPi", ["z"], {}, [1]*10
    yield "_Z10max_atomicPi", ["z"], {"z":[0xffffffff]*10}, list(range(10))
    yield "_Z10cas_atomicPi", ["z"], {}, [1]*10
    # The first four kernels share an unsigned launch guard. Exercise both
    # a partial block and a bound above INT_MAX (all four lanes active).
    yield "_Z9addScalarPjij", ["z", 2, 0x80000000], {"z": [0xffffffff, 2, 3, 4]}, [1, 4, 5, 6]
    yield "_Z12markSegmentsPKjPjj", ["a", "z", 3], {"a": [2, 3, 0, 1]}, [1, 0, 1, 1]
    yield "_Z18getVerticesMappingPKjS0_Pjj", ["a", "b", "z", 3], {
        "a": [2, 3, 0, 1], "b": [6, 8, 9, 4]}, [9, 0, 6, 8]
    # Check each output separately. Prefill the other with its expected bits.
    edges = [4, 3, 8, 0]
    weights = [0x40000000, 0x3f800000, 0x40400000, 0]
    for first in (True, False):
        dst = ["z", "w"] if first else ["w", "z"]
        yield "_Z12makeNewEdgesPKjS0_S0_PKfPjPfj", ["a", "b", "c", "d", *dst, 3], {
            "a": [1, 0, 2, 3], "b": [4, 8, 3, 0], "c": [2, 0, 1, 3],
            "d": [0x3f800000, 0x40000000, 0x40400000, 0], "w": weights if first else edges
        }, edges if first else weights
    yield "kernelFunction", ["z"], {}, [(32-i) & 0xffffffff for i in range(64)]
    values = list(range(2048))
    yield "_Z4copyPfS_ii", ["z", "a", 64, 32], {"a": values}, values
    bits = [0, 0x80000000, 1, 0x7f800000, 0x7fc01234, 0xff800000, 0x3f800000, 42]
    yield "_Z11negateArrayPKfPfi", ["a", "z", 7], {"a": bits}, [x ^ 0x80000000 for x in bits[:-1]] + [0]

    yield "_Z15invalidateLoopsPKjS0_Pjj", ["a","b","z",3], {
        "a":[0,1,2,3], "b":[4,4,3,7], "z":[1,2,2,3]}, [0xffffffff,2,0xffffffff,3]
    for first in (True,False):
        out = ["z","w"] if first else ["w","z"]
        labels, ids = [12,4,2,0], [0xffffffff,1,2,0]
        yield "_Z18calculateEdgesInfoPKjS0_S0_PKfPjS3_jj", ["a","b","c","d",*out,3,10], {
            "a":[2,0,2,1], "b":[4,9,2,7], "c":[0xffffffff,3,4,7], "d":[0]*4,
            "w":ids if first else labels}, labels if first else ids
        keys, vals = [1,9,2,8], [11,19,12,18]
        yield "_Z18bitonicMergeGlobalPjS_S_S_jjjj", [*out,"a","b",4,4,1,1], {
            "a":[9,1,2,8],"b":[19,11,12,18],"w":vals if first else keys
        }, keys if first else vals
    yield ("_ZN3cub17CUB_300102_SM_8906detail19adjacent_difference34DeviceAdjacentDifference"
           "InitKernelINS2_19AgentDifferenceInitIPjjiLb1EEES5_jiEEvT0_PT1_T2_i"), [
               "a","z",3,2], {"a":[1,2,3,4]}, [0,2,4,0]
    yield "_Z7a_minusPfS_", ["a","z"], {"a":[0x40000000]}, [0xc0000000,0,0,0]
    yield "_Z21updateHeightmapKernelPfP6float2j", ["z","a",4], {
        "a":[0x40000000,0]*4}, [0x40000000,0xc0000000,0x40000000,0xc0000000]

    # Aliased input and output expose the exact trip count of both loops.
    for count in (0, 1, 3, 4, 11):
        yield "_Z9incKernelPiS_ii", ["z","z",3,count], {
            "z":[1,2,3,4]}, [1+count,2+count,3+count,4]
    yield "_Z13getSuccessorsPKjS0_Pjjj", ["a","b","z",3,6], {
        "a":[0,1,4,0],"b":[1,3,8,2,6,9]}, [1,2,9,0]
    yield "_Z12removeCyclesPjj", ["z",3], {"z":[1,0,2,3]}, [0,0,2,3]


def reductions(directory, index, evaluate, probe=False):
    for name, case in reduction_cases(probe):
        evaluate(directory/index[name], name, case)


def reduction_cases(probe=False):
    """Keep inactive-source shuffle diagnostics separate from passing cases."""
    for kind in ("i", "f", "d"):
        variants = [] if probe else [(v, 64, "") for v in (0, 1, 2, 3)]
        for block in (1, 2, 4, 8, 16, 32, 64, 128, 256, 512):
            if (block < 32) == probe:
                variants.extend([(4, block, ""), (5, block, ""),
                                 (6, block, "Lb0E"), (6, block, "Lb1E")])
            if (kind != "i") == probe:
                variants.extend([(7, block, "Lb0E"), (7, block, "Lb1E")])
        if not probe:
            variants.append((7, 1024, "Lb1E"))
        for variant, threads, pow2 in variants:
            template = f"Lj{threads}E" if variant >= 4 else ""
            suffix = "EvPKT_PS0_j" if variant == 7 else "EvPT_S1_j"
            name = f"_Z7reduce{variant}I{kind}{template}{pow2}{suffix}"
            span = threads * (2 if variant >= 3 and pow2 != "Lb0E" else 1)
            n = span + span // 2 + 1
            if variant >= 6:
                n = span * (2 if threads == 1024 else 4) if pow2 == "Lb1E" else span * 3 + 1
            fmt = "u32" if kind == "i" else "f32"
            expected = [sum(i + 1 for i in range(n) if (i // span) % 2 == group)
                        for group in range(2)]
            case = dict(grid=[2, 1, 1], block=[threads, 1, 1],
                        dynamic_shared=max(64, threads) * 4,
                        bufs={"x": {fmt + "_lin": [1, 1, n]}, "z": {"zeros": 8}},
                        params=[{"buf": "x"}, {"buf": "z"}, {"u32": n}],
                        check={"buf": "z", fmt: expected, "max_ulp": 0})
            if kind == "d":
                # Check both words. Single-precision ULP checks would lose the low bits.
                def words(values):
                    return [word for x in values for word in struct.unpack("<II", struct.pack("<d", x))]
                case["dynamic_shared"] *= 2
                case["bufs"] = {"x": {"u32": words(range(1, n+1))}, "z": {"zeros": 16}}
                case["check"] = dict(buf="z", u32=words(expected), max_ulp=0)
            yield name, case


def zero_down_cases():
    """Keep the original probe inputs and oracle. Only the absent-lane policy differs."""
    for name, case in reduction_cases(probe=True):
        yield name, dict(case, inactive_shuffle_down="zero")


def check_cooperative_reductions(directory, index, evaluate):
    for name, case in cooperative_cases():
        evaluate(directory/index[name], name, case)
    for name, case in cooperative.cases():
        evaluate(directory/index[name], name, case)


def cooperative_cases():
    # The 64-thread cases sum a nonuniform input with a one-element tail.
    for kind in ("i","f","d"):
        for name in (f"_Z9cg_reduceI{kind}EvPT_S1_j",f"_Z20multi_warp_cg_reduceI{kind}Lm64ELm32EEvPT_S1_j"):
            n=127
            fmt="u32" if kind=="i" else "f32"
            x={fmt+"_lin":[1,1,n]}
            expected=[n*(n+1)//2]
            if kind=="d":
                fmt="u32"
                x={"u32":[w for k in range(1,n+1) for w in struct.unpack("<II",struct.pack("<d",k))]}
                expected=list(struct.unpack("<II",struct.pack("<d",expected[0])))
            case=dict(block=[64,1,1],dynamic_shared=512,
                      bufs={"x":x,"z":{"zeros":len(expected)*4}},
                      params=[{"buf":"x"},{"buf":"z"},{"u32":n}],
                      check={"buf":"z",fmt:expected,"max_ulp":0})
            yield name, case
    for threads in (128,256,512,1024):
        for kind in ("i","f","d"):
            name=f"_Z20multi_warp_cg_reduceI{kind}Lm{threads}ELm{threads//2}EEvPT_S1_j"
            n=2*threads
            fmt="u32" if kind=="i" else "f32"
            x={fmt+"_fill":[1,n]}
            expected=[n]
            if kind=="d":
                fmt="u32"
                x={"u32":[0,0x3ff00000]*n}
                expected=list(struct.unpack("<II",struct.pack("<d",n)))
            case=dict(grid=[1,1,1],block=[threads,1,1],dynamic_shared=128,
                      bufs={"x":x,"z":{"zeros":len(expected)*4}},
                      params=[{"buf":"x"},{"buf":"z"},{"u32":n}],
                      check={"buf":"z",fmt:expected,"max_ulp":0})
            yield name, case


def check_fence_reductions(directory, index, evaluate):
    for name, case in fence_cases():
        evaluate(directory/index[name], name, case)


def fence_cases():
    # Two CTAs publish partial sums. Single-pass also merges them into slot 0.
    # Preserve the M22 inputs while adding a ramp that distinguishes the CTAs.
    for threads in (32,64,128,256,512):
        for power in (0,1):
            name = f"_Z16reduceSinglePassILj{threads}ELb{power}EEvPKfPfj"
            n = 4*threads - (1-power)
            case = dict(grid=[2,1,1], block=[threads,1,1], dynamic_shared=threads*4,
                        bufs={"x": {"f32_fill": [1,n]}, "z": {"zeros": 8}},
                        params=[{"buf":"x"},{"buf":"z"},{"u32":n}],
                        check={"buf":"z","f32":[n,n-2*threads],"max_ulp":0})
            yield name, case
    for threads in (1,2,4,8,16,32,64,128,256,512):
        for power in (0,1):
            for single in (True,False):
                op="16reduceSinglePass" if single else "15reduceMultiPass"
                name=f"_Z{op}ILj{threads}ELb{power}EEvPKfPfj"
                n=4*threads-(1-power)
                expected=[sum(range(1,2*threads+1)),sum(range(2*threads+1,n+1))]
                if single: expected[0]+=expected[1]
                case=dict(grid=[2,1,1],block=[threads,1,1],dynamic_shared=max(threads,32)*4,
                          bufs={"x":{"f32_lin":[1,1,n]},"z":{"zeros":8}},
                          params=[{"buf":"x"},{"buf":"z"},{"u32":n}],
                          check={"buf":"z","f32":expected,"max_ulp":0})
                yield name, case


ALIGNED_TYPES = {
    "h": 1, "t": 2, "j": 4, "16RGBA8_misaligned": 4,
    "15LA32_misaligned": 8, "16RGB32_misaligned": 12,
    "17RGBA32_misaligned": 16, "4LA32": 8, "5RGB32": 16,
    "5RGBA8": 4, "6RGBA32": 16, "8RGBA32_2": 32,
}


def aligned_entry(tag):
    suffix = "S1" if tag in ("h", "t", "j") else "S2"
    return f"_Z10testKernelI{tag}EvPT_{suffix}_i"


def check_aligned_types(directory, index, evaluate):
    # NVCC copies aligned RGB32 as a full v4.u32, including its padding.
    # A nonmultiple of the grid stride exercises the unrolled loop and tail.
    def words(data):
        return list(struct.unpack(f"<{len(data)//4}I", data))

    for tag, size in ALIGNED_TYPES.items():
        name = aligned_entry(tag)
        n = 261
        length = n * size
        nbytes = (length + 3) // 4 * 4 + 16
        data = bytes((17*i + 9) % 251 for i in range(nbytes))
        result = data[:length] + bytes([0xa5]) * (nbytes - length)
        case = dict(grid=[2, 1, 1], block=[32, 1, 1],
                    bufs={"x": {"u32": words(data)}, "z": {"u32_fill": [0xa5a5a5a5, nbytes//4]}},
                    params=[{"buf": "z"}, {"buf": "x"}, {"u32": n}],
                    check={"buf": "z", "u32": words(result)})
        evaluate(directory / index[name], name, case)


def word_case(name, params, bufs, expected):
    copy = name == "_Z4copyPfS_ii"
    bufs = {"z": [0] * len(expected), **bufs}
    threads = 2 if name.startswith("_Z18bitonicMerge") else len(expected)
    return dict(grid=[2 if copy else 1, 1, 1], block=[32, 16, 1] if copy else [threads, 1, 1],
                bufs={k: dict(u32=v) for k, v in bufs.items()},
                params=[dict(buf=v) if isinstance(v, str) else dict(u32=v) for v in params],
                check=dict(buf="z", u32=expected, max_ulp=0))


def histogram_case():
    # Six warps accumulate independent partial histograms, then merge bins.
    return dict(grid=[1, 1, 1], block=[192, 1, 1],
                bufs={"x": {"u32": [0xff010100]*377}, "z": {"zeros": 1024}},
                params=[{"buf": "z"}, {"buf": "x"}, {"u32": 377}],
                check={"buf": "z", "u32": [377,754]+[0]*253+[377]})


def ipc_case():
    return dict(grid=[2, 1, 1], block=[3, 1, 1],
                bufs={"z": {"u32": [0xffffffff]*4}},
                params=[{"buf": "z"}, {"u32": 13}, {"u8": 165}],
                check={"buf": "z", "u32": [0xa5a5a5a5]*3 + [0xffffffa5]})


def async_tile_case(name):
    n = 16
    a = [(i*3+j)%7-3 for i in range(n) for j in range(n)]
    b = [(i+5*j)%11-5 for i in range(n) for j in range(n)]
    expected = [sum(a[i*n+k]*b[k*n+j] for k in range(n)) for i in range(n) for j in range(n)]
    return dict(grid=[1, 1, 1], block=[n, n+2 if "MultiStageSharedState" in name else n, 1],
                bufs={"x": {"f32": a}, "y": {"f32": b}, "z": {"zeros": 4*n*n}},
                params=[{"buf": "z"}, {"buf": "x"}, {"buf": "y"}, {"u32": n}, {"u32": n}],
                check={"buf": "z", "f32": expected, "max_ulp": 0})


def check_half_products(directory, index, evaluate):
    for name in ("_Z30scalarProductKernel_intrinsicsPK7__half2S1_Pfm",
                 "_Z26scalarProductKernel_nativePK7__half2S1_Pfm"):
        # 128 lanes, two full trips and a partial third. Per pair the
        # products are (1 * 2, 0.5 * -1), exactly representable in half.
        n = 267
        evaluate(directory/index[name], name, dict(
            block=[128,1,1], params=[{"buf":"x"},{"buf":"y"},{"buf":"z"},{"u64":n}],
            bufs={"x":{"u32_fill":[0x38003c00,n]}, "y":{"u32_fill":[0xbc004000,n]},
                  "z":{"zeros":4}},check={"buf":"z","f32":[1.5*n],"max_ulp":0}))


def check(directory, report, evaluate):
    rows = [r for r in map(json.loads, report.read_text().splitlines()) if r["stage"] == "g13"]
    check_entries(directory, rows, evaluate)


def check_entries(directory, rows, evaluate):
    """Emit the same independent cases for an explicit file and entry inventory."""
    index = {r["entry"]: r["file"] for r in rows}
    from qualify import samples
    for file, entry, _, case in samples(directory):
        evaluate(directory/file, entry, json.loads(case), file)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "sample.ptx"
        for name, params, bufs, expected in cases():
            # Isolate one self-contained entry, as in the coverage scanner.
            source = (directory / index[name]).read_text()
            entry = re.search(r"\.visible\s+\.entry\s+" + re.escape(name) + r"\(.*?^\}", source, re.M | re.S)
            if not entry:
                raise ValueError(name)
            path.write_text(source.partition(".address_size 64")[0] + ".address_size 64" + "\n" + entry[0] + "\n")
            case = word_case(name, params, bufs, expected)
            evaluate(path,name,case,index[name])
        # The shared-state pipeline needs a producer warp in addition to the 16x16 consumers.
        for name in sorted(k for k in index if "MatrixMulAsyncCopy" in k):
            source=(directory/index[name]).read_text()
            entry=re.search(r"\.visible\s+\.entry\s+"+re.escape(name)+r"\(.*?^\}",source,re.M|re.S)
            path.write_text(source.partition(".address_size 64")[0]+".address_size 64\n"+entry[0]+"\n")
            case = async_tile_case(name)
            evaluate(path,name,case,index[name])
    # Keep the original poll case and separately check the complete module
    # under the launch-specific collective policy.
    for name in (execution_cases.SPLIT_TILE, execution_cases.PIPELINE_TILE):
        evaluate(directory/index[name], name, dict(async_tile_case(name), split_barrier="collective"))
    # Exercise byte parameters and an unaligned tail without overwriting the sentinel.
    name = "_Z12simpleKernelPcic"
    for row in rows:
        if row["entry"] == name:
            evaluate(directory/row["file"], name, ipc_case(), row["file"])
    name = "_Z18histogram256KernelPjS_j"
    evaluate(directory/index[name], name, histogram_case())
    check_fence_reductions(directory,index,evaluate)
    check_aligned_types(directory,index,evaluate)
    for name, _, case in pitch_images():
        evaluate(directory/index[name], name, case)
    check_cooperative_reductions(directory,index,evaluate)
    name="_Z18simplePrintfKerneli"
    expected=[f"[{i}, {j}]:\t\tValue is:-19\n" for i in range(2) for j in range(3)]
    evaluate(directory/index[name],name,
             dict(params=[{"i32":-19}],grid=[2,1,1],block=[3,1,1]),expected_printf=expected)
    # The standalone condition handle is a writable u32 consumed by the host.
    for name,value,condition in [
        ("_Z14ifGraphKernelAPcy",3,1),
        ("_Z17doWhileLoopKernelPcy",1,0),
        ("_Z19capturedWhileKernelPcy",7,6),
        ("_Z18switchGraphKernelAPcy",3,3),
    ]:
        # Both while kernels update the input counter too. Compare the
        # complete memory image for those two-output calls.
        case = dict(bufs={"x":{"u32":[value]},"condition":{"u32":[99]}},
                    params=[{"buf":"x"},{"buf":"condition"}])
        if "While" not in name:
            case["check"]={"buf":"condition","u32":[condition],"max_ulp":0}
        evaluate(directory/index[name],name,case)
    for name,words in [("_Z13kernelDefault7param_tPi",1024),("_Z16kernelLargeParam13param_large_tPi",8000)]:
        data=list(range(1,words+1))
        evaluate(directory/index[name],name,dict(
            bufs={"out":{"u32":[0]}}, params=[{"bytes":list(struct.pack(f"<{words}I",*data))},{"buf":"out"}],
            check={"buf":"out","u32":[sum(data)],"max_ulp":0}))
    name = "_Z12atomicKernelPi"
    evaluate(directory/index[name], name, single_lane_atomics())
    name = "_Z18simpleAssertKerneli"
    evaluate(directory/index[name], name, dict(
        block=[32,1,1], bufs={"sentinel":{"u32":[123]}}, params=[{"u32":32}],
        check={"buf":"sentinel","u32":[123]}))
    for name in ["_Z18surfaceWriteKernelPfiiy","_Z15flipSurfaceBitsyii"]:
        write=name.startswith("_Z18")
        width=16 if write else 4
        data=list(range(width*2))
        bufs={"dst":{"surface":{"shape":[width,2],"bytes":data}}}
        dims=[{"u32":4},{"u32":2}]
        if write:
            output=list(range(11,19))
            bufs["src"]={"u32":output}
            params=[{"buf":"src"},*dims,{"buf":"dst"}]
        else:
            output=list(struct.unpack("<II",bytes(255-x for x in data)))
            params=[{"buf":"dst"},*dims]
        evaluate(directory/index[name],name,dict(block=[4,2,1],params=params,bufs=bufs,
            check={"buf":"dst","u32":[width,2,1,0x4b530001,*output],"max_ulp":0}))
    check_stereo(directory, index, evaluate)
    check_asian_option(directory, index, evaluate)
    reductions(directory,index,evaluate)
    for name, case in zero_down_cases():
        evaluate(directory/index[name], name, case)
    check_math(directory,index,evaluate)
    check_matrix(directory,index,evaluate)
    check_calls(directory,index,evaluate)
    check_vectors(directory,index,evaluate)
    run_case = execution_cases.workload(directory, index, evaluate)
    execution_cases.tiles(run_case)
    execution_cases.scratch_and_warps(run_case)
    execution_cases.asian_payoffs(run_case)
    execution_cases.sobol_initializers(run_case)
    execution_cases.cache_segments(run_case)
    execution_cases.vectors(run_case)
    execution_cases.memory(run_case)
    execution_cases.collectives(run_case)
    execution_cases.segmented_prefix(run_case)
    dct.fixtures(run_case)
    dct.tiled_fixtures(run_case)
    denoise.fixtures(run_case)
    denoise.bilateral(run_case)
    execution_cases.ray_angles(run_case)
    video_cases.fixtures(run_case)
    video_cases.nvsci(run_case)
    texture_cases.fixtures(run_case)
    execution_cases.walsh_haar(run_case)
    execution_cases.sobol_points(run_case)
    denoise.fixtures(run_case, full=True)
    execution_cases.mandelbrot(run_case)
    execution_cases.mandelbrot(run_case, refine=True)
    optical.resample(run_case)
    optical.derivatives(run_case)
    optical.jacobi(run_case)
    bicubic.fixtures(run_case)
    volume.transfer(run_case)
    volume.render(run_case)
    volume.filter_volume(run_case)
    convolution.fixtures(run_case)
    convolution.fixtures(run_case, asymmetric=True)
    execution_cases.remove_cycles(run_case)
    execution_cases.invalidate_loops(run_case)
    execution_cases.block_sums(run_case)
    execution_cases.images(run_case)
    execution_cases.contended_atomic(run_case)
    execution_cases.radix_sums(run_case)
    execution_cases.adjacent_differences(run_case)
    execution_cases.sorting_networks(run_case)
    bitonic.fixtures(run_case)
    recursive_filter.fixtures(run_case)
    execution_cases.image_scans(run_case)
    warp_buckets.fixtures(run_case)
    warp_buckets.partition(run_case)
    image_math.postprocess(run_case)
    image_math.spectrum(run_case)
    fourier.fixtures(run_case)
    control_cases.fixtures(run_case)
    image_math.sinewave(run_case)
    execution_cases.scan_initializers(run_case)
    execution_cases.thrust_vectors(run_case)
    execution_cases.single_tile_scans(run_case)
    execution_cases.radix_sorts(run_case)
    execution_cases.sampled_images(run_case)
    execution_cases.surface_images(run_case)
    execution_cases.sobel(run_case)
    execution_cases.sobel(run_case, callback=True)
    execution_cases.shared_callback(run_case)
    device_vectors.fixtures(run_case)
    execution_cases.output_masks(run_case)
    execution_cases.fft_padding(run_case)
    execution_cases.complex_product(run_case)
    execution_cases.large_parameters(run_case)
    execution_cases.find_reductions(run_case)
    execution_cases.merge_partitions(run_case)
    execution_cases.merge_tiles(run_case)
    execution_cases.tree_sweeps(run_case)
    for count in (1211, 1237, 1279):
        execution_cases.select_flags(run_case, count)
    execution_cases.pi_counts(run_case)
    execution_cases.box_filters(run_case)
    execution_cases.radix_sweeps(run_case)
    execution_cases.radix_sweeps(run_case, paired=False)
    execution_cases.radix_histograms(run_case)
    execution_cases.radix_histograms(run_case, spread=True)
    for item in print_cases.PRINTS.values():
        evaluate(directory/f"cuda-samples_cpp_{item.stem}.ptx", item.entry, item.inputs(),
                 expected_printf=[item.message])
    for name, stem in (execution_cases.GRAPH_MARKERS | execution_cases.CUB_MARKERS).values():
        evaluate(directory/f"cuda-samples_cpp_{stem}.ptx", name, execution_cases.marker_case())

    # Pack both vectors and their FP64 norm in a single checked output. The
    # single CTA flips the high bit of the grid barrier twice, restoring zero.
    name = "_Z28normVecByDotProductAWBarrierPfS_Pdi"
    evaluate(directory/index[name],name,dict(
        block=[32,1,1],dynamic_shared=256,grid_sync="sync",
        bufs={"a":{"u32":[0x3f800000]*128+[0,0]},"sync":{"zeros":8}},
        params=[{"buf":"a"},{"u64":256},{"u64":512},{"u32":64}],
        check={"buf":"a","u32":[0x3e000000]*128+[0,0x40200000]}))


def check_vectors(directory, index, evaluate):
    # The pinned module declares 193 global bytes. After alignment, sixteen
    # CAS words precede the object and data slots. Check the entire heap image
    # after each independent dispatch, including both released occupancy words.
    def heap(words):
        return {"__kir_heap":{"zeros":1048640,"u32_at":words}}

    empty = {0:1, 1:1, 16:64, 20:65808, 22:0xffffffff}
    ptr = {"u32":[272,0]}
    name = "_Z12vectorCreatePP9ContainerIiEi"
    evaluate(directory/index[name],name,dict(
        params=[{"buf":"p"},{"u32":16}],bufs={"p":{"zeros":8}},
        check={"buf":"p",**ptr},check_globals=heap(empty)))
    name = "_Z13containerFillPP9ContainerIiE"
    evaluate(directory/index[name],name,dict(
        params=[{"buf":"p"}],bufs={"p":ptr},globals=heap(empty | {16400:99}),
        check_globals=heap(empty | {22:0})))
    name = "_Z16containerConsumePP9ContainerIiEPi"
    evaluate(directory/index[name],name,dict(
        params=[{"buf":"p"},{"buf":"z"}],bufs={"p":ptr,"z":{"zeros":4}},
        globals=heap(empty | {22:0,16400:73}),check_globals=heap(empty | {16400:73}),
        check={"buf":"z","u32":[73]}))
    name = "_Z15containerDeletePP9ContainerIiE"
    evaluate(directory/index[name],name,dict(
        params=[{"buf":"p"}],bufs={"p":ptr},globals=heap(empty),
        check_globals=heap(empty | {0:0,1:0,16:16})))
    for name in ("_Z12placementNewPi","_Z13complexVectorPi"):
        evaluate(directory/index[name],name,dict(
            params=[{"buf":"z"}],bufs={"z":{"u32":[99]}},
            check={"buf":"z","u32":[0]}))


def check_calls(directory, index, evaluate):
    name = newton.ENTRY
    for bounds in [(1., 1.), (0., 2.)]:
        evaluate(directory/index[name], name, newton.case(bounds))
    # Algorithm 2 selects the recursive solver. Output slots are separated by
    # 65,536 intervals, even when launching one lane.
    for bounds in [(1.,1.), (0.,2.), (0.01,4.)]:
        evaluate(directory/index[name],name,dict(block=[1,1,1],
            params=[{"buf":"a"},{"buf":"b"},{"bytes":list(struct.pack("<dd",*bounds))},{"u32":2}],
            bufs={"a":{"zeros":4194304},"b":{"zeros":4}}))

    # Function handles follow the module definition order, starting at one.
    # A constant image distinguishes Sobel (zero), box (180), and threshold (255).
    for shared, name in [(True, "_Z11SobelSharedP6uchar4tssssfiPFhhfEy"),
                         (False, "_Z8SobelTexPhjiifiPFhhfEy")]:
        for choice,point,output in [(0,0,0),(1,0,180),(1,3,255)]:
            dims = ([{"u16":v} for v in (8,2,16,8,2)] if shared else
                    [{"u32":v} for v in (8,8,2)])
            evaluate(directory/index[name],name,dict(
                grid=[1 if shared else 2,1,1],block=[4,2 if shared else 1,1],dynamic_shared=64,
                globals={"blockFunction_table":{"u32":[1,0,2,0]}},
                params=[{"buf":"z"},*dims,{"f32":1},{"u32":choice},{"u64":point},{"buf":"t"}],
                bufs={"t":{"texture":{"shape":[8,2],"rgba_u32":[180,0,0,0]*16}},
                      "z":{"u32_fill":[0x55555555,4]}},
                check={"buf":"z","u32_fill":[output*0x01010101,4]}))


def check_matrix(directory, index, evaluate, *, selected=None):
    # Non-symmetric inputs in A row-major and B column-major order. Alpha,
    # beta and the C tile all contribute to the independently computed result.
    for name, fmt in [
        ("_Z21simple_wmma_gemm_immaPKhS0_PKiPiiiiii","B"),
        ("_Z16simple_wmma_gemmP6__halfS0_PfS1_iiiff","e"),
        ("_Z20simple_wmma_bf16gemmP13__nv_bfloat16S0_PfS1_iiiff","bf"),
        ("_Z20simple_wmma_tf32gemmPfS_S_S_iiiff","f"),
        ("_Z16simple_wmma_gemmPdS_S_S_iiidd","d"),
    ]:
        if selected is not None and name not in selected:
            continue
        n = 8 if fmt=="d" else 16
        a = [(7*i+3*k+1)%11 for i in range(n) for k in range(n)]
        b = [(2*j+k+5)%13 for j in range(n) for k in range(n)]
        c = [i%17 for i in range(n*n)]
        d = [2*sum(a[i*n+k]*b[j*n+k] for k in range(n))+3*c[i*n+j]
             for i in range(n) for j in range(n)]
        def packed(values, code):
            raw = b"".join(struct.pack("<f",x)[2:] if code=="bf" else
                           struct.pack("<"+code,x) for x in values)
            return list(struct.unpack("<"+"I"*(len(raw)//4),raw))
        acc = {"B":"I","d":"d"}.get(fmt,"f")
        expected = packed(d,acc)
        scale = [{"u32":v} if fmt=="B" else {"u64":struct.unpack("<Q",struct.pack("<d",v))[0]}
                 if fmt=="d" else {"f32":v} for v in [2,3]]
        evaluate(directory/index[name],name,dict(block=[32,1,1],
            params=[{"buf":x} for x in "abcz"]+[{"u32":n}]*3+scale,
            bufs={"a":{"u32":packed(a,fmt)},"b":{"u32":packed(b,fmt)},
                  "c":{"u32":packed(c,acc)},"z":{"zeros":len(expected)*4}},
            check={"buf":"z","u32":expected}))


def pitch_images():
    for name in ("_Z10shiftArrayPfiiiiiy","_Z16shiftPitchLinearPfiiiiiy"):
        for sampler,wanted in (("point",[2,3,4,4,6,7,8,8]),
                               ("linear",[1.5,2.5,3.5,4,3.5,4.5,5.5,6])):
            texture = dict(shape=[4,2],filter=sampler,coordinates="normalized",
                           rgba_f32=[v for x in range(1,9) for v in (x,0,0,1)])
            case = dict(grid=[1,1,1],block=[4,2,1],
                        bufs={"x":{"texture":texture},"z":{"zeros":32}},
                        params=[{"buf":"z"},*[{"u32":n} for n in (4,4,2,1,0)],{"buf":"x"}],
                        check={"buf":"z","f32":wanted,"max_ulp":0})
            yield name, sampler, case


def cube_image():
    # Each face has a distinct asymmetric pattern to detect swaps and flips.
    texels = [v for i in range(1, 25) for v in (i, 0, 0, 1)]
    return dict(block=[2, 2, 1], params=[{"buf": "z"}, {"u32": 2}, {"buf": "t"}],
                bufs={"t": {"texture": {"shape": [2, 2, 6], "coordinates": "normalized",
                                        "rgba_f32": texels}}, "z": {"zeros": 96}},
                check={"buf": "z", "f32": [-i for i in range(1, 25)], "max_ulp": 0})


def check_math(directory, index, evaluate):
    def run(name, block, params, bufs, check=None):
        case = dict(block=block, params=[{"buf": x} if isinstance(x, str) else
                    {"u32": x} if isinstance(x, int) else {"f32": x} for x in params], bufs=bufs)
        if check:
            case["check"] = dict(buf="z", f32=check, max_ulp=0)
        evaluate(directory/index[name], name, case)

    name = "_Z15transformKernelPfiy"
    evaluate(directory/index[name], name, cube_image())
    evaluate(directory/index[bindless.MIPMAP], bindless.MIPMAP, bindless.mipmap())
    evaluate(directory/index[bindless.RENDER], bindless.RENDER, bindless.render())
    # The first allocation starts at arena offset zero. Sample both levels
    # via a table of 64-bit handles, including negative and clamped LODs.
    name = "_Z8d_renderP6uchar4jjfy"
    for level,expected in [(-1,0xff0000ff),(0.75,0xffff0000),(5,0xffff0000)]:
        evaluate(directory/index[name],name,dict(block=[2,2,1],
            params=[{"buf":"z"},{"u32":2},{"u32":2},{"f32":level},{"buf":"t"}],
            bufs={"a":{"mipmap":[{"shape":[2,2],"coordinates":"normalized","rgba_f32":[1,0,0,1]*4},
                                  {"shape":[1,1],"coordinates":"normalized","rgba_f32":[0,0,1,1]}]},
                  "t":{"texture":{"shape":[1,1],"rgba_u32":[0,0,0,0]}},"z":{"zeros":16}},
            check={"buf":"z","u32":[expected]*4}))

    # Exercise multiple trips around each timer loop. Ticks are virtual.
    for name in ("_Z10clockBlockl", "_Z5delayx"):
        evaluate(directory/index[name], name, dict(
            block=[32,1,1], params=[{"u64":80}], bufs={"unused":{"zeros":4}}))
    name = "_Z15waitWithTimeoutxPbPxPVi"
    evaluate(directory/index[name],name,dict(block=[1,1,1],
        params=[{"u64":80},{"buf":"flag"},{"buf":"ticks"},{"buf":"poll"}],
        bufs={key:{"zeros":8} for key in ["dummy","flag","ticks","poll"]}))

    check_half_products(directory, index, evaluate)

    for name, case in asian_paths():
        evaluate(directory/index[name], name, case)

    name = "_Z14d_preintegrateif10cudaExtentyyy"
    # Both diagonal and off-diagonal paths sample a transfer function.
    texture = {"texture":{"shape":[2],"coordinates":"normalized",
                          "rgba_f32":[0.25,0.5,0.75,0.0,0.5,0.75,1.0,0.0]}}
    evaluate(directory/index[name],name,dict(
        block=[2,2,1], params=[{"u32":0},{"f32":1},{"bytes":list(struct.pack("<QQQ",2,2,1))},
                               {"buf":"t"},{"buf":"t"},{"buf":"z"}],
        bufs={"t":texture,"z":{"surface":{"shape":[32,2,1],"bytes":[0]*64}}}))

    name = "_Z27CUDAkernelQuantizationFloatPfi"
    # Exact half steps, with both signs and a nonuniform quantization matrix.
    source = (directory/index[name]).read_text()
    table = re.search(r"Q\[128\] = \{([^}]+)", source)[1]
    q = struct.unpack("<64H", bytes(map(int,table.split(","))).ljust(128, bytes(1)))
    factors = [-2.5, -1.25, 0.25, 1.5] * 16
    run(name, [8,8,1], ["z",8], {"z":{"f32":[a*b for a,b in zip(q,factors)]}},
        [a*b for a,b in zip(q,[-3,-1,0,2]*16)])

    # Compare complete output arenas when samples have multiple outputs.
    run("_Z8sinewavePfjjf", [4,1,1], ["z",4,4,0.5], {"z":{"zeros":64}})
    run("_Z18monte_carlo_kernelPA2_fPfS1_jf", [4,1,1], ["a","b","z",8,1.0],
        {"a":{"zeros":64},"b":{"zeros":32},"z":{"zeros":4}})
    for lanes in (1, 4):
        evaluate(directory/index[monte_carlo.PI], monte_carlo.PI, monte_carlo.pi_case(lanes))
    evaluate(directory/index[print_cases.GROUP_ENTRY], print_cases.GROUP_ENTRY, print_cases.group_case(),
             expected_printf=print_cases.group_messages())
    for name in tensor_gemm.ENTRIES:
        evaluate(directory/index[name], name, tensor_gemm.case(name))
    evaluate(directory/index[dxtc.ENTRY], dxtc.ENTRY, dxtc.case())
    for name in conjugate.LABELS.values():
        evaluate(directory/index[name], name, conjugate.case(name))
    for name in marching.LABELS.values():
        evaluate(directory/index[name], name, marching.case(name))
    evaluate(directory/index[grid_barrier.NORMALIZE], grid_barrier.NORMALIZE, grid_barrier.normalize())
    evaluate(directory/index[grid_barrier.REDUCTION], grid_barrier.REDUCTION, grid_barrier.reduction())
    evaluate(directory/index[pricing.BINOMIAL], pricing.BINOMIAL, pricing.binomial_case())
    evaluate(directory/index[pricing.BLACK], pricing.BLACK, pricing.black_case())
    for name in (jacobi.FINAL, jacobi.UPDATE):
        evaluate(directory/index[name], name, jacobi.case(name))
    for name, case in ((eigen.SMALL, eigen.small()), (eigen.ONE, eigen.one()),
                       (eigen.MULTI, eigen.multi()), (eigen.PARTITION, eigen.partition())):
        evaluate(directory/index[name], name, case)
    for bits, name in nbody.BODIES.items():
        evaluate(directory/index[name], name, nbody.case(bits))
    for case in (quasirandom.generate_case(0), quasirandom.generate_case(),
                 quasirandom.generate_case(0x7fffffe0)):
        evaluate(directory/index[quasirandom.GENERATOR], quasirandom.GENERATOR, case)
    evaluate(directory/index[quasirandom.INVERSE], quasirandom.INVERSE, quasirandom.inverse_case())
    for name, stem in monte_carlo.INITIALIZERS.values():
        for lanes in (1, 2, 4):
            evaluate(directory/f"cuda-samples_cpp_{stem}.ptx", name, monte_carlo.init_case(lanes))
    for bits, name in monte_carlo.ESTIMATORS.items():
        for samples in (21, 24):
            evaluate(directory/index[name], name, monte_carlo.estimate_case(bits, samples))
    tex = {"texture":{"shape":[64],"rgba_f32":[v for i in range(64) for v in (i,1,0,0)]}}
    for name in ("_Z22spPostprocess2D_kernelP6float2S0_jjjjfy",
                 "_Z21spPreprocess2D_kernelP6float2S0_jjjjfy",
                 "_Z18spProcess2D_kernelP6float2S0_S0_jjjffyy"):
        params = (["z","a","a",4,8,16,0.25,0.125,"a","a"] if "spProcess" in name else
                  ["z","a",4,8,16,1,0.25,"a"])
        run(name,[16,1,1],params,{"a":tex,"z":{"zeros":512}})
    # Zero volatility keeps each path at a payoff of two.
    evaluate(directory/index[pricing.PRICE], pricing.PRICE, pricing.price_case())


def check_stereo(directory, index, evaluate):
    """The right-hand image shifts the same ramp by exactly one pixel."""
    name = "_Z21stereoDisparityKernelPjS_S_iiiiyy"
    bufs = {"z": {"zeros": 32 * 8 * 4}}
    for image, shift in [("left", 0), ("right", 1)]:
        rgba = []
        for _ in range(8):
            for x in range(32):
                rgba.extend([max(0, x - shift) * 0x01010101, 0, 0, 0])
        bufs[image] = {"texture": {"shape": [32, 8], "rgba_u32": rgba}}
    images = [{"buf": "left"}, {"buf": "right"}]
    case = dict(
        block=[32, 8, 1], bufs=bufs,
        params=[*images, {"buf": "z"}, {"u32": 32}, {"u32": 8},
                {"i32": -1}, {"i32": 1}, *images],
        check={"buf": "z", "u32": [8 + 1] * 256, "max_ulp": 0},
    )
    evaluate(directory / index[name], name, case)


def single_lane_atomics():
    """Private storage, one lane, fifty rounds without host or peer observers."""
    return dict(block=[1, 1, 1], params=[{"buf": "z"}], bufs={"z": {"zeros": 40}},
                check={"buf": "z", "u32": [500, 0, 0, 0, 14, 88, 0, 0, 1, 0]})


def asian_paths():
    for ty in ("f", "d"):
        # Two paths with three steps, zero volatility and zero drift.
        name = execution_cases.ASIAN_PATH[ty]
        words = [0x3f800000] if ty == "f" else [0, 0x3ff00000]
        yield name, dict(
            block=[2,1,1], params=[{"buf":"z"},{"buf":"rng"},{"buf":"option"},{"u32":2},{"u32":3}],
            bufs={"rng":{"zeros":96},"option":{"zeros":80},"z":{"zeros":24*len(words)}},
            check={"buf":"z","u32":words*6})


def check_asian_option(directory, index, evaluate):
    """Average five simulated price ratios per path, then reduce call payoffs."""
    name = "_Z12computeValueIdEvPT_PKS0_PK11AsianOptionIS0_Ejj"
    paths = [[(i + 2 * t + 4) / 16 for i in range(8)] for t in range(5)]
    values = [v for step in paths for v in step]
    payoffs = [max(sum(path) * 80 / len(paths) - 55, 0) for path in zip(*paths)]

    def double_words(xs):
        return list(struct.unpack(f"<{2 * len(xs)}I", struct.pack(f"<{len(xs)}d", *xs)))

    case = dict(
        block=[8, 1, 1], dynamic_shared=64,
        bufs={
            "prices": {"u32": double_words(values)},
            "option": {"u32": double_words([80, 55]) + [0] * 14},
            "result": {"zeros": 8},
        },
        params=[{"buf": "result"}, {"buf": "prices"}, {"buf": "option"},
                {"u32": 8}, {"u32": len(paths)}],
        check={"buf": "result", "u32": double_words([sum(payoffs)]), "max_ulp": 0},
    )
    evaluate(directory / index[name], name, case)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--report", type=Path, default=Path("target/cuda-coverage.jsonl"))
    parser.add_argument("--cli", type=Path, default=Path("target/release/fabimacptx"))
    parser.add_argument("--results", type=Path, help="write per-case JSONL evidence")
    parser.add_argument("--probe-shuffles", action="store_true",
                        help="diagnose partial-warp reductions outside the passing set")
    parser.add_argument("--only", help="replay one fixture by its full SHA-256 ID")
    args = parser.parse_args()
    label = "replay" if args.only else "shuffles" if args.probe_shuffles else "current"
    results = args.results or Path(f"target/m-{label}.cases.jsonl")
    with results.open("w") as output:
        runner = FixtureRunner(args.directory, args.report, args.cli, output, args.only)
        if args.probe_shuffles:
            runner.command.append("--probe-shuffles")
            index = {r["entry"]: r["file"] for r in map(json.loads, args.report.read_text().splitlines())}
            failures = []

            def probe(*values):
                try:
                    runner(*values)
                except FixtureFailure as exc:
                    failures.append(str(exc))

            reductions(args.directory, index, probe, probe=True)
            if failures:
                raise SystemExit(f"{len(failures)}/{len(runner.ids)} failed, see {results}\n{failures[0]}")
        else:
            check(args.directory, args.report, runner)
        if args.only and not runner.ids:
            parser.error("unknown fixture ID for this corpus and fixture set")
