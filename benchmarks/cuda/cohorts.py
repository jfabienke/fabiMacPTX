"""Reviewed Direct IOGPU cases, keyed by label, with full PTX module and logical limits."""
import convolution
import dct
import denoise
from check_samples import ALIGNED_TYPES, aligned_entry
from execution_cases import (ADJACENT_INIT, COMPACT_INIT, CUBES, FILL, KEY_INIT, MANDELBROT, MANDEL_REFINE,
                             PI_STEM, RADIX_POLICIES,
                             RADIX_STEM, ROTATIONS, SCAN_INIT, SEGMENTED_SWEEP, SELECT_SWEEP, SIGHT,
                             SOBEL_COPY, SOBEL_MODULES, TABULATE, TREE_STEM, UNINITIALIZED, UNIQUE_SWEEP,
                             adjacent_name, find_name, histogram_name, merge_name, onesweep_name, partition_name,
                             radix_sort_name, radix_sum_name, scan_name)
from print_cases import PRINTS
from silicon import Access, MANDEL_EDGES, refinement_access

TRANSPOSE = "6_Performance_transpose_transpose"
VECTORS = {
    "zero_copy": ("_Z12vectorAddGPUPfS_S_i", "0_Introduction_simpleZeroCopy_simpleZeroCopy", Access(59)),
    "nvrtc": ("vectorAdd", "0_Introduction_vectorAdd_nvrtc_vectorAdd_kernel", Access(59)),
    "vec_add": ("_Z6vecAddPfS_S_i", "0_Introduction_vectorAdd_vectorAdd", Access(59)),
    "ordered": ("_Z12vectorAddGPUPKfS0_Pfi",
                "2_Concepts_and_Techniques_streamOrderedAllocation_streamOrderedAllocation", Access(59)),
    "graph_square": ("_Z11squareArrayPKfPfi", "3_CUDA_Features_graphMemoryNodes_graphMemoryNodes", Access(59)),
    "init": ("_Z9initValuePff", "5_Domain_Specific_dwtHaar1D_dwtHaar1D", Access()),
    "sequence": ("_Z12sequence_gpuPii", "2_Concepts_and_Techniques_inlinePTX_inlinePTX", Access(59)),
    "jit": ("myKernel", "3_CUDA_Features_ptxjit_ptxjit_kernel", Access()),
    "pattern": ("_Z18writePatternKernelPiii", "3_CUDA_Features_dmabufInterop_dmabufInterop", Access(59)),
    "memcpy": ("_Z13memcpy_kernelPiS_m", "3_CUDA_Features_StreamPriorities_StreamPriorities", Access()),
}

ALIGNED = {
    f"copy_{tag}": (aligned_entry(tag), "6_Performance_alignedTypes_alignedTypes",
                    Access(active_bytes=261*size))
    for tag, size in ALIGNED_TYPES.items()
}

TILES = {
    "copy": ("_Z4copyPfS_ii", TRANSPOSE, Access()),
    "copy_shared": ("_Z13copySharedMemPfS_ii", TRANSPOSE, Access(shared_bytes=4096)),
    "padded": ("_Z24transposeNoBankConflictsPfS_ii", TRANSPOSE, Access(shared_bytes=4224)),
    "diagonal": ("_Z17transposeDiagonalPfS_ii", TRANSPOSE, Access(shared_bytes=4224)),
    "fine": ("_Z20transposeFineGrainedPfS_ii", TRANSPOSE, Access(shared_bytes=4224)),
    "coarse": ("_Z22transposeCoarseGrainedPfS_ii", TRANSPOSE, Access(shared_bytes=4224)),
    "gaussian": ("_Z11d_transposePjS_ii", "5_Domain_Specific_recursiveGaussian_recursiveGaussian_cuda",
                 Access(shared_bytes=1088)),
}

# Both input tiles must fit. Keep the 32x32 launches out of this group.
DRIVER = "0_Introduction_matrixMulDrv_matrixMul_kernel"
STAGING = "3_CUDA_Features_globalToShmemAsyncCopy_globalToShmemAsyncCopy"
MATRICES = {
    "driver8": ("matrixMul_bs8_64bit", DRIVER, Access(shared_bytes=512)),
    "driver16": ("matrixMul_bs16_64bit", DRIVER, Access(shared_bytes=2048)),
    "naive": ("_Z14MatrixMulNaiveILi16EEvPfS0_S0_ii", STAGING, Access(shared_bytes=2048)),
    "large_chunk": ("_Z24MatrixMulNaiveLargeChunkILi16EEvPfS0_S0_ii", STAGING,
                    Access(shared_bytes=2048)),
}

VOTE = "0_Introduction_simpleVoteIntrinsics_simpleVoteIntrinsics"
OCEAN = "4_CUDA_Libraries_oceanFFT_oceanFFT_kernel"
COLLECTIVES = {
    "migration": ("kernelFunction", "2_Concepts_and_Techniques_threadMigration_threadMigration_kernel",
                  Access()),
    "height": ("_Z23updateHeightmapKernel_yPfP6float2j", OCEAN, Access()),
    "slope": ("_Z20calculateSlopeKernelPfP6float2jj", OCEAN, Access()),
    "vote_any": ("_Z14VoteAnyKernel1PjS_i", VOTE, Access()),
    "vote_all": ("_Z14VoteAllKernel2PjS_i", VOTE, Access()),
    "uniform_update": ("_Z13uniformUpdateP5uint4Pj", "2_Concepts_and_Techniques_scan_scan",
                       Access(shared_bytes=4, in_place=True)),
    "uniform_add": ("_Z11uniform_addPiS_i", "2_Concepts_and_Techniques_shfl_scan_shfl_scan",
                    Access(shared_bytes=4, in_place=True)),
    "verify_pattern": ("_Z19verifyPatternKernelPiiiS_", "3_CUDA_Features_dmabufInterop_dmabufInterop",
                       Access(59, atomic=True)),
}

BINS = "0_Introduction_simpleAtomicIntrinsics_simpleAtomicIntrinsics"
TREE = TREE_STEM
PARTIAL = {
    "add_scalar": ("_Z9addScalarPjij", TREE, Access(in_place=True)),
    "increment_bin": ("_Z9incrementPi", BINS, Access(in_place=True)),
    "max_bin": ("_Z3maxPi", BINS, Access(in_place=True)),
    "cas_bin": ("_Z3casPi", BINS, Access(in_place=True)),
    "saxpy": ("_Z5saxpyfPK6float4S1_PS_m", "3_CUDA_Features_cudaCompressibleMemory_saxpy", Access()),
    "representatives": ("_Z18getRepresentativesPKjPjj", TREE, Access()),
    "compact": ("_Z13compactVoxelsPjS_S_j", "5_Domain_Specific_marchingCubes_marchingCubes_kernel",
                Access()),
}

# H04 uses the original two-block fixtures and full physical SIMD groups.
REDUCTION = "2_Concepts_and_Techniques_reduction_reduction_kernel"
MULTIPASS = "2_Concepts_and_Techniques_threadFenceReduction_threadFenceReduction"
THREADS = (32, 64, 128, 256, 512)
TREES = {
    f"tree{version}_{kind}": (f"_Z7reduce{version}I{kind}EvPT_S1_j", REDUCTION,
                              Access(shared_bytes=256, read_once=True))
    for version in range(4) for kind in ("i", "f")
}
SHUFFLES = {
    f"down{version}_{kind}_{threads}": (
        f"_Z7reduce{version}I{kind}Lj{threads}EEvPT_S1_j", REDUCTION,
        Access(shared_bytes=max(64, threads)*4, read_once=True))
    for threads in THREADS for version in (4, 5) for kind in ("i", "f")
}
STRIDED = {
    f"stride_{kind}_{threads}_{power}": (
        f"_Z7reduce6I{kind}Lj{threads}ELb{power}EEvPT_S1_j", REDUCTION,
        Access(shared_bytes=max(64, threads)*4, read_once=True))
    for threads in THREADS for power in (0, 1) for kind in ("i", "f")
    if (kind, threads, power) != ("i", 64, 0)  # Already counted in N05.
}
PARTIAL_SUMS = {
    f"multipass_{threads}_{power}": (
        f"_Z15reduceMultiPassILj{threads}ELb{power}EEvPKfPfj", MULTIPASS,
        Access(shared_bytes=threads*4, read_once=True))
    for threads in THREADS for power in (0, 1)
}
COOPERATIVE = {
    f"{label}_{kind}": (f"_Z{stem}I{kind}{tile}EvPT_S1_j", REDUCTION,
                        Access(shared_bytes=512, read_once=True))
    for label, stem, tile in (("cg", "9cg_reduce", ""), ("multi", "20multi_warp_cg_reduce", "Lm64ELm32E"))
    for kind in ("i", "f")
}
BLOCK_SUMS = {
    "dot": ("_Z13scalarProdGPUPfS_S_ii", "2_Concepts_and_Techniques_scalarProd_scalarProd",
            Access(shared_bytes=4096, read_once=True)),
    "bins64": ("_Z22mergeHistogram64KernelPjS_j", "2_Concepts_and_Techniques_histogram_histogram64",
               Access(shared_bytes=1024, read_once=True)),
    "bins256": ("_Z23mergeHistogram256KernelPjS_j", "2_Concepts_and_Techniques_histogram_histogram256",
                Access(shared_bytes=1024, read_once=True)),
}

# The second integer redux only includes lanes holding a warp subtotal.
def masked_sums(sizes):
    return {
        f"redux_{threads}_{power}": (
            f"_Z7reduce7IiLj{threads}ELb{power}EEvPKT_PS0_j", REDUCTION,
            Access(shared_bytes=max(64, threads)*4, read_once=True, masked_reduction=True))
        for threads in sizes for power in (0, 1)
    }


FULL_REDUCE7 = {
    f"reduce7_{kind}_1024": (f"_Z7reduce7I{kind}Lj1024ELb1EEvPKT_PS0_j", REDUCTION,
                             Access(shared_bytes=4096, read_once=True))
    for kind in ("i", "f")
}

SMALL_PARTIAL_SUMS = {
    f"small_multipass_{threads}_{power}": (
        f"_Z15reduceMultiPassILj{threads}ELb{power}EEvPKfPfj", MULTIPASS,
        Access(shared_bytes=128, read_once=True, masked_reduction=True))
    for threads in (16, 8, 4, 2, 1) for power in (0, 1)
}

# H06 keeps the original diagnostic inputs. The launch binds KIR down_zero.
SMALL_BLOCKS = (1, 2, 4, 8, 16)


def small_shuffle_sums(kind):
    return {
        f"small{version}_{kind}_{threads}_{power or 'plain'}": (
            f"_Z7reduce{version}I{kind}Lj{threads}E{power}EvPT_S1_j", REDUCTION,
            Access(shared_bytes=512 if kind == "d" else 256, read_once=True, masked_reduction=True))
        for threads in SMALL_BLOCKS
        for version, power in ((4, ""), (5, ""), (6, "Lb0E"), (6, "Lb1E"))
    }


def floating_shuffle_sums(kind):
    return {
        f"reduce7_{kind}_{threads}_{power}": (
            f"_Z7reduce7I{kind}Lj{threads}ELb{power}EEvPKT_PS0_j", REDUCTION,
            Access(shared_bytes=max(64, threads)*(8 if kind == "d" else 4),
                   read_once=True, masked_reduction=True))
        for threads in SMALL_BLOCKS + THREADS for power in (0, 1)
    }

# These double-precision launches have full warps and use standard shuffle semantics.
DOUBLE_TREES = {
    f"tree{version}_d": (f"_Z7reduce{version}IdEvPT_S1_j", REDUCTION,
                         Access(shared_bytes=512, read_once=True))
    for version in range(4)
}
DOUBLE_SHUFFLES = {
    f"full{version}_d_{threads}_{power or 'plain'}": (
        f"_Z7reduce{version}IdLj{threads}E{power}EvPT_S1_j", REDUCTION,
        Access(shared_bytes=max(64, threads)*8, read_once=True))
    for threads in THREADS
    for version, power in ((4, ""), (5, ""), (6, "Lb0E"), (6, "Lb1E"))
}
DOUBLE_COOPERATIVE = {
    "cg_d": ("_Z9cg_reduceIdEvPT_S1_j", REDUCTION, Access(shared_bytes=512, read_once=True)),
    "multi_d": ("_Z20multi_warp_cg_reduceIdLm64ELm32EEvPT_S1_j", REDUCTION,
                Access(shared_bytes=512, read_once=True)),
}

# H08 uses full modules even for fixtures originally checked in isolation.
GRADIENT = "4_CUDA_Libraries_conjugateGradientCudaGraphs_conjugateGradientCudaGraphs"
POINTWISE = {
    "mpi_sqrt": ("_Z15simpleMPIKernelPfS_", "0_Introduction_simpleMPI_simpleMPI", Access()),
    "negate": ("_Z11negateArrayPKfPfi", "3_CUDA_Features_graphMemoryNodes_graphMemoryNodes", Access(7)),
    "minus": ("_Z7a_minusPfS_", GRADIENT, Access(1)),
    "ratio": ("_Z8r1_div_xPfS_S_", GRADIENT, Access()),
    "pixels": ("_Z11cudaProcessPji", "0_Introduction_simpleCUDA2GL_simpleCUDA2GL", Access()),
}


def graph_sums(variant):
    stem = f"3_CUDA_Features_simpleCudaGraphs_simpleCudaGraphs_{variant}"
    return {
        f"{variant}_sum": ("_Z6reducePfPdmm", stem, Access(shared_bytes=144, read_once=True)),
        f"{variant}_final": ("_Z11reduceFinalPdS_m", stem, Access(shared_bytes=144, read_once=True)),
    }


MULTI_GPU = {
    "partial_gpu": ("_Z12reduceKernelPfPKfi", "0_Introduction_simpleMultiGPU_simpleMultiGPU",
                    Access(shared_bytes=40, read_once=True)),
}
HALF_PRODUCTS = {
    f"half_{method}": (name, "0_Introduction_fp16ScalarProduct_fp16ScalarProduct",
                       Access(shared_bytes=512, read_once=True))
    for method, name in (("intrinsics", "_Z30scalarProductKernel_intrinsicsPK7__half2S1_Pfm"),
                         ("native", "_Z26scalarProductKernel_nativePK7__half2S1_Pfm"))
}
ASYNC_TILES = {
    label: (f"_Z{len(stem)}{stem}ILi16EEvPfPKfS2_ii", STAGING,
            Access(shared_bytes=size, read_once=True))
    for label, stem, size in (
        ("single", "MatrixMulAsyncCopySingleStage", 2048),
        ("chunk", "MatrixMulAsyncCopyLargeChunk", 2048),
        ("staged", "MatrixMulAsyncCopyMultiStage", 5120),
        ("staged_chunk", "MatrixMulAsyncCopyMultiStageLargeChunk", 5120),
    )
}
LARGE_TILES = {
    "cuda32": ("_Z13MatrixMulCUDAILi32EEvPfS0_S0_ii", "0_Introduction_matrixMul_matrixMul",
               Access(shared_bytes=8192, read_once=True)),
    "unified32": ("_Z20matrixMultiplyKernelPfS_S_j", "6_Performance_UnifiedMemoryPerf_matrixMultiplyPerf",
                  Access(shared_bytes=8192, read_once=True)),
}
WMMA = {
    f"wmma_{kind}": (name, f"3_CUDA_Features_{kind}TensorCoreGemm_{kind}TensorCoreGemm", Access())
    for kind, name in (
        ("tf32", "_Z20simple_wmma_tf32gemmPfS_S_S_iiiff"),
        ("imma", "_Z21simple_wmma_gemm_immaPKhS0_PKiPiiiiii"),
        ("bf16", "_Z20simple_wmma_bf16gemmP13__nv_bfloat16S0_PfS1_iiiff"),
        ("cuda", "_Z16simple_wmma_gemmP6__halfS0_PfS1_iiiff"),
    )
}

IPC_NAME = "_Z12simpleKernelPcic"
IPC = {
    "ipc": (IPC_NAME, "0_Introduction_simpleIPC_simpleIPC", Access(active_bytes=13)),
    "inc_copy": ("_Z9incKernelPiS_ii", "0_Introduction_simpleMultiCopy_simpleMultiCopy",
                 Access(3, in_place=True)),
}
ORDERED_IPC = {
    "ordered_ipc": (IPC_NAME, "2_Concepts_and_Techniques_streamOrderedAllocationIPC_streamOrderedAllocationIPC",
                    Access(active_bytes=13)),
    "byte_votes": ("_Z14VoteAnyKernel3Pbi", VOTE, Access(write_masks={"z": "110"*64+"111"*32})),
}
SCATTER = {
    "segment": ("_Z12markSegmentsPKjPjj", TREE, Access(write_masks={"z": "1111000011111111"})),
    "vertices": ("_Z18getVerticesMappingPKjS0_Pjj", TREE, Access(write_masks={"z": "1111000011111111"})),
    "successors": ("_Z13getSuccessorsPKjS0_Pjjj", TREE, Access(write_masks={"z": "1"*12+"0"*4})),
    "adjacent": ("_ZN3cub17CUB_300102_SM_8906detail19adjacent_difference34DeviceAdjacentDifference"
                 "InitKernelINS2_19AgentDifferenceInitIPjjiLb1EEES5_jiEEvT0_PT1_T2_i", TREE,
                 Access(write_masks={"z": "0000111111110000"})),
}
PAIRED_OUTPUTS = {
    "edges": ("_Z12makeNewEdgesPKjS0_S0_PKfPjPfj", TREE,
              Access(write_masks=dict.fromkeys("zw", "1"*12+"0"*4))),
    "edge_info": ("_Z18calculateEdgesInfoPKjS0_S0_PKfPjS3_jj", TREE,
                  Access(write_masks=dict.fromkeys("zw", "1"*12+"0"*4))),
    "bitonic": ("_Z18bitonicMergeGlobalPjS_S_S_jjjj",
                "2_Concepts_and_Techniques_sortingNetworks_bitonicSort",
                Access(write_masks=dict.fromkeys("zw", "1"*16))),
}

# These fixtures assign one output word to each of ten independent lanes.
WORD_ATOMICS = {
    "signed_max": ("_Z10max_atomicPi", BINS, Access(atomic=True, lane_atomic="max")),
    "compare_swap": ("_Z10cas_atomicPi", BINS, Access(atomic=True, lane_atomic="cas")),
}
ISOLATED_ATOMICS = {
    f"{stem}_{suffix}": (f"_Z{len(symbol)}{symbol}Pi", BINS,
                         Access(atomic=True, lane_atomic="sc_add" if stem == "increment" else "sc_cas"))
    for suffix in ("std", "cuda") for stem in ("increment", "max", "cas")
    for symbol in [f"{stem}_atomic_{suffix}"]
}
SHARED_HISTOGRAM = {
    "histogram256": ("_Z18histogram256KernelPjS_j", "2_Concepts_and_Techniques_histogram_histogram256",
                     Access(read_once=True, shared_histogram=True, shared_bytes=6144)),
}


def single_pass(sizes):
    # One flag at shared offset zero, then a 16-byte aligned dynamic tile.
    return {
        f"single_{threads}_{power}": (
            f"_Z16reduceSinglePassILj{threads}ELb{power}EEvPKfPfj", MULTIPASS,
            Access(shared_bytes=16+4*max(32, threads), read_once=True,
                   masked_reduction=threads < 32, publication=True))
        for threads in sizes for power in (0, 1)
    }


RADIX_SUMS = {
    f"radix_sum_{label}": (radix_sum_name(policy), RADIX_STEM, Access(in_place=True, shared_bytes=2336))
    for label, policy in zip(("float", "float_uint", "float_float", "uint", "uint_uint"),
                             RADIX_POLICIES, strict=True)
}
TREE_SUM = {
    "tree_radix_sum": (radix_sum_name("jj"), TREE, Access(in_place=True, shared_bytes=2336)),
}
BYTE_HISTOGRAM = {
    "histogram64": ("_Z17histogram64KernelPjP5uint4j", "2_Concepts_and_Techniques_histogram_histogram64",
                    Access(read_once=True, byte_shared=True, shared_bytes=4096)),
}
SEGMENTS = {
    "boundaries": (ADJACENT_INIT, TREE, Access(write_masks={"z": "0000"+"1"*136})),
    **{f"heads_{alias}_{width}": (adjacent_name(alias, width), TREE,
                                 Access(byte_shared=True, shared_bytes=3584))
       for alias in (0, 1) for width in (32, 64)},
}


def paired_words(count, shared=0):
    return Access(shared_bytes=shared, write_masks=dict.fromkeys("zw", "1"*(4*count)))


VECTOR_TAILS = {
    "modulate": ("_Z14modulateKernelPfS_i", "5_Domain_Specific_fastWalshTransform_fastWalshTransform",
                 Access(in_place=True)),
    "init_float4": ("_Z4initP6float4S0_fm", "3_CUDA_Features_cudaCompressibleMemory_saxpy", paired_words(64)),
    "init_vectors": ("_Z11initVectorsPfS_i", GRADIENT, paired_words(64)),
    "mem_map": ("memMapIpc_kernel", "3_CUDA_Features_memMapIPCDrv_memMapIpc_kernel", Access(active_bytes=137)),
}
BITONIC = "2_Concepts_and_Techniques_sortingNetworks_bitonicSort"
ODD_EVEN = "2_Concepts_and_Techniques_sortingNetworks_oddEvenMergeSort"
MERGES = {
    "global_stage": ("_Z18oddEvenMergeGlobalPjS_S_S_jjjj", ODD_EVEN, paired_words(64)),
    "bitonic_merge": ("_Z18bitonicMergeSharedPjS_S_S_jjj", BITONIC, paired_words(1024, 8192)),
}
SHARED_SORTS = {
    "odd_even": ("_Z22oddEvenMergeSortSharedPjS_S_S_jj", ODD_EVEN, paired_words(1024, 8192)),
    "bitonic": ("_Z17bitonicSortSharedPjS_S_S_jj", BITONIC, paired_words(1024, 8192)),
    "descending": ("_Z18bitonicSortShared1PjS_S_S_", BITONIC, paired_words(1024, 8192)),
}

SCAN_INITIALIZERS = {
    "tree_tiles": (SCAN_INIT.format("j"), TREE, Access()),
    "sight_tiles": (SCAN_INIT.format("f"), SIGHT, Access()),
}
COMPACT_INITIALIZERS = {
    "cube_tiles": (SCAN_INIT.format("j"), CUBES, Access()),
    **{f"compact_{state}": (COMPACT_INIT.format(state, counter), TREE,
                           Access(write_masks={"z": "1"*(69*stride), "w": "1"*width}))
       for state, counter, stride, width in (("i", "l", 8, 8), ("j", "j", 8, 4), ("y", "m", 16, 8))},
}
KEY_INITIALIZERS = {
    f"keys_{fmt}": (KEY_INIT.format(fmt), TREE, Access(write_masks={"z": "1"*276, "w": "0000"+"1"*144}))
    for fmt in ("j", "m")
}
THRUST_VECTORS = {
    "tabulate": (TABULATE, TREE, Access()),
    "fill": (FILL, TREE, Access()),
    "float_fill": (UNINITIALIZED.format("f", "f"), SIGHT, Access()),
    "byte_fill": (UNINITIALIZED.format("h", "h"), SIGHT, Access()),
}


def tile_scans(operation, stem):
    return {
        f"{operation}_{index}": (scan_name(operation, index), stem,
                                 Access(shared_bytes=7696, single_tile_scan=True))
        for index in ("j", "m")
    }

# Match the pinned frame sizes of the O3 strict kernels independently of
# the CLI's arena descriptor. Re-review if spill allocation changes.
RADIX_KEYS = {
    "uint_keys": (radix_sort_name("jNS0_8NullTypeE"), RADIX_STEM, Access(radix_frame=12804)),
    "float_keys": (radix_sort_name("fNS0_8NullTypeE"), RADIX_STEM, Access(radix_frame=12632)),
}
RADIX_UINT_PAIRS = {"uint_uint": (radix_sort_name("jj"), RADIX_STEM, Access(radix_frame=29516))}
RADIX_FLOAT_PAIRS = {
    f"float_{value}": (radix_sort_name(policy), RADIX_STEM, Access(radix_frame=29336))
    for value, policy in (("uint", "fj"), ("float", "ff"))
}
TREE_PAIRS = {"tree_uint_uint": (radix_sort_name("jj"), TREE, Access(radix_frame=29516))}

PITCH = "0_Introduction_simplePitchLinearTexture_simplePitchLinearTexture"
PITCH_AND_CUBE = {
    "array_point": ("_Z10shiftArrayPfiiiiiy", PITCH, Access()),
    "pitch_linear": ("_Z16shiftPitchLinearPfiiiiiy", PITCH, Access()),
    "cube": ("_Z15transformKernelPfiy", "0_Introduction_simpleCubemapTexture_simpleCubemapTexture", Access()),
}
SAMPLED = {
    "slice": ("_Z8d_renderPjjjfy", "0_Introduction_simpleTexture3D_simpleTexture3D_kernel", Access()),
    "layer": ("_Z15transformKernelPfiiiy", "0_Introduction_simpleLayeredTexture_simpleLayeredTexture",
              Access(write_masks={"z": "0"*32+"1"*32})),
    "rgb": ("_Z4CopyPjiiy", "2_Concepts_and_Techniques_imageDenoising_imageDenoising", Access()),
}
SOBEL_COPIES = {
    label: (SOBEL_COPY, stem, Access())
    for label, stem in zip(("functions_copy", "sobel_copy"), SOBEL_MODULES, strict=True)
}
SOBEL_COPIES["complex_product"] = ("_Z27modulateAndNormalize_kernelP6float2S0_if",
                                  "5_Domain_Specific_convolutionFFT2D_convolutionFFT2D",
                                  Access(in_place=True))
TRANSFORMS = {
    label: (name, f"0_Introduction_{stem}", Access(image_module="rotate"))
    for label, (name, stem) in zip(("texture", "surface_texture", "driver_texture"), ROTATIONS, strict=True)
}
SURFACES = {
    "surface_write": ("_Z18surfaceWriteKernelPfiiy", "0_Introduction_simpleSurfaceWrite_simpleSurfaceWrite",
                      Access(image_module="write")),
    "surface_flip": ("_Z15flipSurfaceBitsyii", "8_Platform_Specific_Tegra_cudaNvSciBufMultiplanar_imageKernels",
                     Access(image_module="flip")),
}

FP64_TILE = {
    "dmma": ("_Z16simple_wmma_gemmPdS_S_S_iiidd", "3_CUDA_Features_dmmaTensorCoreGemm_dmmaTensorCoreGemm",
             Access(loop_repeats=[0, 1])),
}
STEREO = {
    "disparity": ("_Z21stereoDisparityKernelPjS_S_iiiiyy", "5_Domain_Specific_stereoDisparity_stereoDisparity",
                  Access(shared_bytes=4608, loop_repeats=[2])),
}
LARGE_PARAMS = {
    "default": ("_Z13kernelDefault7param_tPi", "6_Performance_LargeKernelParameter_LargeKernelParameter",
                Access(param_words=1024, loop_repeats=[31, 217])),
    "large": ("_Z16kernelLargeParam13param_large_tPi", "6_Performance_LargeKernelParameter_LargeKernelParameter",
              Access(param_words=8000, loop_repeats=[249])),
}


def print_group(labels):
    return {key: (PRINTS[key].entry, PRINTS[key].stem, Access(print_case=key)) for key in labels}


def find_stage(stage):
    return {f"{stage}_{bits}": (find_name(stage, bits == 64), TREE_STEM,
            Access(shared_bytes=152, byte_shared=True, read_once=True, cub_layout=f"{stage}{bits}",
                   write_masks={"z": "1"+"0"*7+"1"*8})) for bits in (32, 64)}


PARTITIONS = {
    f"partition_{bits}": (partition_name(bits == 64), TREE_STEM, Access(cub_layout=f"partition{bits}"))
    for bits in (32, 64)
}


def digit_histograms(policies, stem=RADIX_STEM):
    group = {}
    for policy in policies:
        # Fifteen backedges in the compiled code. Three are taken, all
        # uniformly. No lock retry may be taken by these single-writer cases.
        repeats = [0, 1, 3 if policy[0] == "f" else 1]+[0]*10+[1, 0]
        access = Access(digit_histogram=True, shared_bytes=4096, read_once=True, loop_repeats=repeats)
        label = "digits_"+(policy[0] if "NullType" in policy else policy)
        group[label] = (histogram_name(policy), stem, access)
    return group


def merge_tiles(merge):
    # Rows are in CTA/warp order, columns in ascending branch PC order.
    # The two merge CTAs follow different paths after clearing shared memory.
    if merge:
        clear = [16]*5+[15]*3
        first = [7, 8, 9, 9, 9, 9, 8, 7]
        second = [6, 8, 9, 9, 9, 9, 8, 7]
        repeats = [[clear[i], first[i], 0] for i in range(8)]
        repeats.extend([clear[i], 0, second[i]] for i in range(8))
    else:
        repeats = [[0, 0, searches, 7] for searches in (42, 44, 44, 44, 43, 44, 44, 42)]
    stage = "merge" if merge else "block"
    return {
        f"{stage}_{bits}": (merge_name(merge, bits == 64), TREE_STEM,
                            Access(shared_bytes=16912, cub_layout=f"{stage}{bits}", warp_repeats=repeats))
        for bits in (32, 64)
    }


REMOVE_CYCLES = {
    "cycles": ("_Z12removeCyclesPjj", TREE_STEM,
               Access(in_place=True, write_masks={"z": "1"*64+"0"*192})),
}
INVALIDATE_LOOPS = {
    # Two out of every four edges are internal. Only 29 of 32 lanes participate.
    "invalidate": ("_Z15invalidateLoopsPKjS0_Pjj", TREE_STEM,
                   Access(in_place=True, write_masks={"z": ("1"*8+"0"*8)*7+"1"*4+"0"*12})),
}
SEGMENT_PREFIX = {
    "prefix": ("_Z20scanExclusiveShared2PjS_S_jj", "2_Concepts_and_Techniques_scan_scan",
               Access(shared_bytes=2048, loop_repeats=[4])),
}
SHUFFLE_PREFIX = {
    "inclusive": ("_Z14shfl_scan_testPiiS_", "2_Concepts_and_Techniques_shfl_scan_shfl_scan",
                  Access(in_place=True, shared_bytes=8, two_warp_scan=True,
                         warp_repeats=[[31, 5, 31, 31, 1], [31, 5, 31, 0, 0]])),
}

UNIQUE_KEYS = {
    f"unique_{bits}": (UNIQUE_SWEEP.format(index, value, value), TREE_STEM,
                       Access(shared_bytes=2816, cub_layout=f"unique{bits}",
                              warp_repeats=[[0, n]+[0]*14 for n in (3, 2)]))
    for bits, index, value in ((32, "j", "j"), (64, "m", "y"))
}
SEGMENT_MIN = {
    f"minimum_{bits}": (SEGMENTED_SWEEP.format(index), TREE_STEM,
                        Access(shared_bytes=18448, cub_layout=f"segmented{bits}", loop_repeats=[0]*10))
    for bits, index in ((32, "j"), (64, "m"))
}
SELECT_FLAGS = {
    "select": (SELECT_SWEEP, TREE_STEM, Access(shared_bytes=5120, cub_layout="select32", loop_repeats=[0]*20)),
}


def paired_sweeps(policies, stem=RADIX_STEM):
    return {
        f"sweep_{policy}": (onesweep_name(policy), stem,
                           Access(radix_sweep=True, shared_bytes=31744, loop_repeats=[0, 1, 0, 0, 0, 0]))
        for policy in policies
    }


def key_sweep(kind, stride):
    return {f"sweep_{kind}_keys": (
        onesweep_name(kind+"NS0_8NullTypeE"), RADIX_STEM,
        Access(radix_sweep=True, radix_frame=stride, shared_bytes=31744, loop_repeats=[0, 1, 0, 0, 0, 0]),
    )}


def pi_counts(variant):
    return {
        f"pi_{variant.lower()}_{kind}": (f"_Z12computeValueI{kind}EvPjPKT_j", PI_STEM.format(variant),
                                      Access(shared_bytes=256, read_once=True, loop_repeats=[2, 5]))
        for kind in "fd"
    }


BOX_STEM = "2_Concepts_and_Techniques_boxFilter_boxFilter_kernel"
BOX_GLOBAL = {
    f"box_{axis}": (f"_Z20d_boxfilter_{axis}_globalPfS_iii", BOX_STEM,
                    Access(loop_repeats=[24, 0, 1, 0, 0, 0, 6, 0, 0]))
    for axis in "xy"
}
BOX_TEXTURE = {
    f"box_tex_{axis}": (f"_Z17d_boxfilter_{axis}_texPfiiiy", BOX_STEM,
                        Access(loop_repeats=[24, 2, 0, 6, 2]))
    for axis in "xy"
}
BOX_RGBA = {
    "box_rgba_x": ("_Z18d_boxfilter_rgba_xPjiiiy", BOX_STEM, Access(loop_repeats=[24, 2, 0, 6, 2])),
    "box_rgba_y": ("_Z18d_boxfilter_rgba_yPjS_iii", BOX_STEM, Access(loop_repeats=[24, 0, 1, 0, 13, 0])),
}


DCT_STEM = "2_Concepts_and_Techniques_dct8x8_dct8x8"
QUANTIZATION = {
    "quantize_float": (dct.FLOAT, DCT_STEM, Access(dct_tile=True, in_place=True)),
    "quantize_short": (dct.SHORT, DCT_STEM, Access(dct_tile=True, in_place=True)),
}
DCT = {
    "dct": (dct.FORWARD, DCT_STEM, Access(dct_tile=True, shared_bytes=512)),
    "idct": (dct.INVERSE, DCT_STEM, Access(dct_tile=True, shared_bytes=512)),
}
TILED_DCT = {
    label: (name, DCT_STEM, Access(shared_bytes=2624, read_once=True))
    for label, name in (("tiled_dct", dct.TILED_FORWARD), ("tiled_idct", dct.TILED_INVERSE))
}
SHORT_DCT = {
    label: (name, DCT_STEM, Access(shared_bytes=2688, in_place=True, byte_shared=True, half_shared=True))
    for label, name in (("short_dct", dct.SHORT_FORWARD), ("short_idct", dct.SHORT_INVERSE))
}


TEXTURE_CONVOLUTION = {
    "texture_rows": (convolution.ROWS+"Pfiiy", convolution.TEXTURE, Access(image_module="convolve")),
    "texture_cols": (convolution.COLS+"Pfiiy", convolution.TEXTURE, Access(image_module="convolve")),
}
TILED_CONVOLUTION = {
    "tile_rows": (convolution.ROWS+"PfS_iii", convolution.SEPARABLE,
                  Access(image_module="convolve", shared_bytes=2560)),
    "tile_cols": (convolution.COLS+"PfS_iii", convolution.SEPARABLE,
                  Access(image_module="convolve", shared_bytes=5184)),
}
BICUBIC = "5_Domain_Specific_bicubicTexture_bicubicTexture_cuda"
FLOW = "5_Domain_Specific_HSOpticalFlow_flowCUDA"


def resampling(pairs):
    # Preserve the last two FP32 words of every row.
    mask = ("1"*32+"0"*8)*4
    return {label: (name, FLOW, Access(write_masks={"z": mask}))
            for label, name in pairs}


def mandelbrot(precisions, *, refine=False):
    module = "5_Domain_Specific_Mandelbrot_Mandelbrot_cuda"
    if refine:
        return {f"refine_{kind}": (MANDEL_REFINE[kind], module, refinement_access(kind))
                for kind in precisions}
    return {f"mandel_{kind}": (MANDELBROT[kind], module, Access(loop_repeats=MANDEL_EDGES[kind]))
            for kind in precisions}


def denoisers(pairs):
    return {
        label: (name, "2_Concepts_and_Techniques_imageDenoising_imageDenoising",
                Access(denoising=True, loop_repeats=denoise.LIMITS[name][2],
                       shared_bytes=256 if name in (denoise.TILE, denoise.TILE_DIAG) else 0))
        for label, name in pairs
    }
