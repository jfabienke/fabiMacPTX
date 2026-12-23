"""Replay a fixed, reviewed CUDA Samples cohort. Offline unless --live is explicit."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import bicubic
import bindless
import bitonic
import check_samples
import cohorts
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
import pipeline
import conjugate
import dxtc
import tensor_gemm
import quasirandom
import newton
from fixture_runner import digest, encode
import guarded
import pricing
import print_cases
import recursive_filter
import reference
import texture_cases
import video_cases
import volume
import warp_buckets
from silicon import Access, CACHE_ACCESS, conjugate_access, dynamic_layout, eigen_access, jacobi_access, marching_access, require, texture_access, xorwow_access
from track_coverage import HERE, HISTORY

RESULTS = HERE/"results"
PINS = RESULTS/"h01-preflight.jsonl"
MODEL = "Mac13,2"
BUILD = "26B131"
ITERS = 32

# Entry, source module stem, logical limits. No scanner rows are used for dispatch.
TRANSPOSE = cohorts.TRANSPOSE
CASES = {
    "double": ("_Z12SimpleKernelPfS_", "0_Introduction_simpleP2P_simpleP2P", Access()),
    "square": ("_Z13square_kernelPKfPfi", "0_Introduction_simpleStreams_simpleStreams", Access(59)),
    "add": ("_Z9AddKernelPKfS0_iPf", "5_Domain_Specific_HSOpticalFlow_flowCUDA", Access(59)),
    "scale": ("_Z15copyP2PAndScalePKiPii",
              "2_Concepts_and_Techniques_streamOrderedAllocationP2P_streamOrderedAllocationP2P",
              Access(59)),
    "increment": ("_Z15incrementKernelPii", "0_Introduction_simpleCallback_simpleCallback",
                  Access(59, in_place=True)),
    "transpose": ("_Z14transposeNaivePfS_ii", TRANSPOSE, Access()),
    "coalesced": ("_Z18transposeCoalescedPfS_ii", TRANSPOSE, Access(shared_bytes=4096)),
}


COHORTS = {
    "h02": CASES,
    "h03a": cohorts.VECTORS,
    "h03b": cohorts.ALIGNED,
    "h03c": cohorts.TILES,
    "h03d": cohorts.MATRICES,
    "h03e": cohorts.COLLECTIVES,
    "h03f": cohorts.PARTIAL,
    "h04a": cohorts.TREES,
    "h04b": cohorts.SHUFFLES,
    "h04c": cohorts.STRIDED,
    "h04d": cohorts.PARTIAL_SUMS,
    "h04e": cohorts.COOPERATIVE,
    "h04f": cohorts.BLOCK_SUMS,
    "h05a": cohorts.masked_sums(cohorts.THREADS),
    "h05b": cohorts.masked_sums((16, 8, 4, 2, 1)),
    "h05c": cohorts.FULL_REDUCE7,
    "h05d": cohorts.SMALL_PARTIAL_SUMS,
    "h06a": cohorts.small_shuffle_sums("i"),
    "h06b": cohorts.small_shuffle_sums("f"),
    "h06c": cohorts.floating_shuffle_sums("f"),
    "h06d": cohorts.small_shuffle_sums("d"),
    "h06e": cohorts.floating_shuffle_sums("d"),
    "h07a": cohorts.DOUBLE_TREES,
    "h07b": cohorts.DOUBLE_SHUFFLES,
    "h07c": cohorts.DOUBLE_COOPERATIVE,
    "h08a": cohorts.POINTWISE,
    "h08b": {**cohorts.MULTI_GPU, **cohorts.graph_sums("capture")},
    "h08c": cohorts.graph_sums("explicit"),
    "h08d": cohorts.HALF_PRODUCTS,
    "h08e": cohorts.ASYNC_TILES,
    "h08f": cohorts.LARGE_TILES,
    "h08g": cohorts.WMMA,
    "h09a": cohorts.IPC,
    "h09b": cohorts.ORDERED_IPC,
    "h09c": cohorts.SCATTER,
    "h09d": cohorts.PAIRED_OUTPUTS,
    "h10a": cohorts.WORD_ATOMICS,
    "h10b": cohorts.ISOLATED_ATOMICS,
    "h10c": cohorts.SHARED_HISTOGRAM,
    "h11a": cohorts.single_pass((32,)),
    "h11b": cohorts.single_pass((64, 128, 256, 512)),
    "h11c": cohorts.single_pass((16, 8, 4, 2, 1)),
    "h12a": cohorts.RADIX_SUMS,
    "h12b": cohorts.TREE_SUM,
    "h13a": cohorts.BYTE_HISTOGRAM,
    "h13b": cohorts.SEGMENTS,
    "h14a": cohorts.VECTOR_TAILS,
    "h14b": cohorts.MERGES,
    "h14c": cohorts.SHARED_SORTS,
    "h15a": cohorts.SCAN_INITIALIZERS,
    "h15b": cohorts.COMPACT_INITIALIZERS,
    "h15c": cohorts.KEY_INITIALIZERS,
    "h15d": cohorts.THRUST_VECTORS,
    "h16a": {k: (*v, Access(return_only=True)) for k, v in execution_cases.GRAPH_MARKERS.items()},
    "h16b": {k: (*v, Access(return_only=True)) for k, v in execution_cases.CUB_MARKERS.items()},
    "h17a": cohorts.tile_scans("inclusive", cohorts.TREE),
    "h17b": cohorts.tile_scans("exclusive", cohorts.CUBES),
    "h17c": cohorts.tile_scans("maximum", cohorts.SIGHT),
    "h19a": cohorts.RADIX_KEYS,
    "h19b": cohorts.RADIX_UINT_PAIRS,
    "h19c": cohorts.RADIX_FLOAT_PAIRS,
    "h19d": cohorts.TREE_PAIRS,
    "h20a": cohorts.PITCH_AND_CUBE,
    "h20b": cohorts.SAMPLED,
    "h20c": cohorts.SOBEL_COPIES,
    "h20d": cohorts.TRANSFORMS,
    "h20e": cohorts.SURFACES,
    "h21a": cohorts.FP64_TILE,
    "h21b": cohorts.STEREO,
    "h21c": cohorts.LARGE_PARAMS,
    "h22a": cohorts.print_group(("if_true", "if_false", "do_body", "captured_body")),
    "h22b": cohorts.print_group(("switch_C", "switch_D", "switch_E", "switch_F")),
    "h22c": cohorts.print_group(("if_handle", "switch_handle", "do_counter", "captured_counter")),
    "h22d": cohorts.print_group(("printf",)),
    "h23a": cohorts.PARTITIONS,
    "h23b": cohorts.find_stage("single"),
    "h23c": cohorts.find_stage("final"),
    "h23d": cohorts.find_stage("grid"),
    "h24a": cohorts.digit_histograms(("jNS0_8NullTypeE", "jj")),
    "h24b": cohorts.digit_histograms(("fNS0_8NullTypeE", "fj", "ff")),
    "h24c": cohorts.digit_histograms(("jj",), cohorts.TREE_STEM),
    "h25a": cohorts.merge_tiles(False),
    "h25b": cohorts.merge_tiles(True),
    "h26a": cohorts.INVALIDATE_LOOPS,
    "h26b": cohorts.SEGMENT_PREFIX,
    "h26c": cohorts.SHUFFLE_PREFIX,
    "h27a": cohorts.UNIQUE_KEYS,
    "h27b": cohorts.SEGMENT_MIN,
    "h27c": cohorts.SELECT_FLAGS,
    "h28a": cohorts.paired_sweeps(("jj",)),
    "h28b": cohorts.paired_sweeps(("fj", "ff")),
    "h28c": cohorts.paired_sweeps(("jj",), cohorts.TREE_STEM),
    "h29a": cohorts.key_sweep("j", 94380),
    "h29b": cohorts.key_sweep("f", 101836),
    "h30a": cohorts.pi_counts("P"),
    "h30b": cohorts.pi_counts("Q"),
    "h31a": cohorts.BOX_GLOBAL,
    "h31b": cohorts.BOX_TEXTURE,
    "h31c": cohorts.BOX_RGBA,
    "h32a": cohorts.REMOVE_CYCLES,
    "h33a": cohorts.QUANTIZATION,
    "h33b": cohorts.DCT,
    "h34a": cohorts.TILED_DCT,
    "h34b": cohorts.SHORT_DCT,
    "h35a": cohorts.denoisers((("knn_diag", denoise.KNN_DIAG), ("knn", denoise.KNN))),
    "h35b": cohorts.denoisers((("nlm2_diag", denoise.TILE_DIAG), ("nlm2", denoise.TILE))),
    "h36a": cohorts.denoisers((("nlm_diag", denoise.NLM_DIAG),)),
    "h36b": cohorts.denoisers((("nlm", denoise.NLM),)),
    "h37a": cohorts.mandelbrot(("f32", "ds")),
    "h37b": cohorts.mandelbrot(("f64",)),
    "h38a": cohorts.mandelbrot(("f32", "ds"), refine=True),
    "h38b": cohorts.mandelbrot(("f64",), refine=True),
    "h39a": cohorts.resampling((("downscale", optical.DOWN), ("upscale", optical.UP))),
    "h39b": cohorts.resampling((("warping", optical.WARP),)),
    "h40a": {"derivatives": (optical.DERIVATIVES, cohorts.FLOW, Access())},
    "h40b": {"jacobi": (optical.JACOBI, cohorts.FLOW, Access(shared_bytes=2176))},
    "h41a": {"linear": (bicubic.LINEAR, cohorts.BICUBIC, Access()),
             "bicubic": (bicubic.SPLINE, cohorts.BICUBIC, Access())},
    "h41b": {"fast_bicubic": (bicubic.FAST, cohorts.BICUBIC, Access()),
             "catrom": (bicubic.CATROM, cohorts.BICUBIC, Access())},
    "h42a": {"integrate": (volume.INTEGRATE, volume.MODULE,
                           Access(image_module="integrate", loop_repeats=[24, 3]))},
    "h42b": {"preintegrate": (volume.PREINTEGRATE, volume.MODULE,
                              Access(image_module="preintegrate", loop_repeats=[24, 24, 24]))},
    "h43a": {"render": (volume.RENDER, "5_Domain_Specific_volumeRender_volumeRender_kernel",
                         Access(image_module="ray", loop_repeats=[24]*5+[0]))},
    "h43b": {"preint": (volume.PRE, volume.MODULE, Access(image_module="ray", loop_repeats=[24]*5+[0])),
             "preint_off": (volume.OFF, volume.MODULE, Access(image_module="ray", loop_repeats=[24]*5+[0]))},
    "h43c": {"regular": (volume.REGULAR, volume.MODULE, Access(image_module="ray", loop_repeats=[24]*5+[53]))},
    "h44a": cohorts.TEXTURE_CONVOLUTION,
    "h44b": cohorts.TILED_CONVOLUTION,
    "h45a": {"filter_volume": (volume.FILTER, "5_Domain_Specific_volumeFiltering_volumeFilter_kernel",
                               Access(image_module="filter3d", loop_repeats=[1, 2]))},
    "h46a": cohorts.TEXTURE_CONVOLUTION,
    "h46b": cohorts.TILED_CONVOLUTION,
    "h47a": {"sobel_texture": ("_Z8SobelTexPhjiify", execution_cases.SOBEL_MODULES[1], Access())},
    "h47b": {"sobel_shared": ("_Z11SobelSharedP6uchar4tssssfy", execution_cases.SOBEL_MODULES[1],
                              Access(shared_bytes=160, byte_shared=True))},
    "h48a": {
        "visibility": ("_Z26computeVisibilities_kernelPKfS0_iPh", "4_CUDA_Libraries_lineOfSight_lineOfSight",
                       Access(write_masks={"z": "1"*61+"000"})),
        "validation": ("_Z11validateGPUPf15negSquareArraysPb", "3_CUDA_Features_graphMemoryNodes_graphMemoryNodes",
                       Access(write_masks={"z": "1000"})),
    },
    "h48b": {
        "fft_kernel": ("_Z16padKernel_kernelPfS_iiiiiiy", "5_Domain_Specific_convolutionFFT2D_convolutionFFT2D",
                       Access(write_masks={"z": "".join("1111" if x in (0, 1, 2, 6, 7) and y in (0, 1, 7)
                                                        else "0000" for y in range(8) for x in range(8))})),
        "fft_data": ("_Z27padDataClampToBorder_kernelPfS_iiiiiiiiy",
                     "5_Domain_Specific_convolutionFFT2D_convolutionFFT2D", Access()),
    },
    "h48c": {"heightmap": ("_Z21updateHeightmapKernelPfP6float2j",
                           "4_CUDA_Libraries_oceanFFT_oceanFFT_kernel", Access())},
    "h49a": {"angles": ("_Z20computeAngles_kernel3RayPfy", "4_CUDA_Libraries_lineOfSight_lineOfSight", Access())},
    "h49b": {"bilateral": (denoise.BILATERAL, "5_Domain_Specific_bilateralFilter_bilateral_kernel",
                            Access(image_module="bilateral", loop_repeats=denoise.BILATERAL_LOOPS))},
    "h50a": {
        "pack_bgr": (video_cases.PACK, video_cases.MODULE+"utils", Access(loop_repeats=[1, 1])),
        "resize_bgr": (video_cases.BGR, video_cases.MODULE+"bgr_resize", Access(loop_repeats=[24, 24, 1])),
    },
    "h50b": {"resize_nv12": (video_cases.NV12, video_cases.MODULE+"nv12_resize",
                             Access(loop_repeats=[24, 24, 0], write_masks={"z": ("1"*16+"0000")*12}))},
    "h50c": {"nv12_to_bgr": (video_cases.CONVERT, video_cases.MODULE+"nv12_to_bgr_planar",
                             Access(loop_repeats=[0]))},
    "h51a": {"texture_volume": (texture_cases.VOLUME, texture_cases.MODULE+"3d",
                               texture_access(texture_cases.VOLUME))},
    "h51b": {"texture_cube": (texture_cases.CUBE, texture_cases.MODULE+"cube",
                             texture_access(texture_cases.CUBE))},
    "h51c": {"texture_image": (texture_cases.IMAGE, texture_cases.MODULE+"2d",
                              texture_access(texture_cases.IMAGE))},
    "h52a": {
        "walsh_stage": ("_Z15fwtBatch2KernelPfS_i", "5_Domain_Specific_fastWalshTransform_fastWalshTransform",
                        Access(read_once=True)),
        "walsh_full": ("_Z15fwtBatch1KernelPfS_i", "5_Domain_Specific_fastWalshTransform_fastWalshTransform",
                       Access(read_once=True, shared_bytes=512, loop_repeats=[3, 2, 1, 3])),
    },
    "h52b": {"haar": ("_Z9dwtHaar1DPfS_S_jji", "5_Domain_Specific_dwtHaar1D_dwtHaar1D",
                      Access(read_once=True, shared_bytes=256, loop_repeats=[0, 0]))},
    "h52c": {"sobol_points": ("_Z15sobolGPU_kerneljjPjPf", "5_Domain_Specific_SobolQRNG_sobol_gpu",
                              Access(read_once=True, shared_bytes=128, loop_repeats=[0, 0, 2]))},
    "h53a": {"rotate_rgba": (video_cases.ROTATE, video_cases.NVSCI,
                             Access(image_module="nvsci", loop_repeats=[0]*4+[24, 24]))},
    "h53b": {"grayscale": (video_cases.GRAYSCALE, video_cases.NVSCI, Access(in_place=True, loop_repeats=[1]))},
    "h54a": {"shared_sort": (bitonic.SHARED, bitonic.MODULE,
                             Access(loop_repeats=[15, 5], shared_bytes=256,
                                    write_masks={"z": "0"*12+"1"*188+"0"*8}))},
    "h54b": {"global_sort": (bitonic.GLOBAL, bitonic.MODULE, Access(loop_repeats=[0, 21, 15, 5, 0]))},
    "h55a": {"recursive": (recursive_filter.SIMPLE, recursive_filter.MODULE,
                           Access(loop_repeats=recursive_filter.REPEATS))},
    "h55b": {"gaussian": (recursive_filter.GAUSSIAN, recursive_filter.MODULE,
                          Access(loop_repeats=recursive_filter.REPEATS))},
    "h56a": {"mipmap": (bindless.MIPMAP, bindless.MODULE,
                         Access(image_module="mipmap", loop_repeats=[24, 24]))},
    "h56b": {"render": (bindless.RENDER, bindless.MODULE,
                         Access(image_module="bindless", loop_repeats=[24, 24]))},
    "h57a": {"rows": (execution_cases.ROW_SCAN, execution_cases.IMAGE_SCAN_MODULE,
                       Access(shared_bytes=512, read_once=True))},
    "h57b": {"columns": (execution_cases.COLUMN_SCAN, execution_cases.IMAGE_SCAN_MODULE,
                          Access(shared_bytes=1152, in_place=True, loop_repeats=[33]))},
    "h58a": {"filter": (warp_buckets.FILTER, warp_buckets.MODULE, Access(loop_repeats=[0]))},
    "h58b": {"buckets": (warp_buckets.MAP, warp_buckets.MODULE, Access(loop_repeats=[0]))},
    "h58c": {"maxima": (warp_buckets.MAX, warp_buckets.MODULE, Access(loop_repeats=[0]))},
    "h59a": {"partition": (warp_buckets.PARTITION, warp_buckets.PARTITION_MODULE,
                             Access(atomic=True, loop_repeats=[0]))},
    "h60a": {"bloom": (image_math.POST, "5_Domain_Specific_postProcessGL_postProcessGL",
                        Access(shared_bytes=240, loop_repeats=image_math.POST_LOOPS))},
    "h60b": {"spectrum": (image_math.OCEAN, "4_CUDA_Libraries_oceanFFT_oceanFFT_kernel",
                           Access(image_module="spectrum", loop_repeats=image_math.OCEAN_LOOPS))},
    "h61a": {"fft_post": (fourier.POST, fourier.MODULE, Access(write_masks=fourier.write_mask(fourier.POST)))},
    "h61b": {"fft_pre": (fourier.PRE, fourier.MODULE, Access())},
    "h61c": {"fft_fused": (fourier.BOTH, fourier.MODULE, Access())},
    "h62a": {"delay": (control_cases.DELAY, control_cases.GRAPH, Access(loop_repeats=[26]))},
    "h62b": {"clock": (control_cases.CLOCK, "3_CUDA_Features_graphMemoryFootprint_graphMemoryFootprint",
                        Access(loop_repeats=[13]))},
    "h62c": {"ready": (control_cases.READY, "6_Performance_UnifiedMemoryPerf_commonKernels",
                        Access(loop_repeats=[0]))},
    "h62d": {"assert_ok": (control_cases.ASSERT, "0_Introduction_simpleAssert_simpleAssert", Access())},
    "h62e": {"timeout": (control_cases.WAIT, control_cases.GRAPH, Access(loop_repeats=[7]))},
    "h63a": {"wave": (image_math.WAVE, "5_Domain_Specific_simpleVulkan_SineWaveSimulation",
                       Access(image_module="wave", loop_repeats=[0, 31, 24, 0, 24, 0, 0]))},
    "h64a": {"sobel_threshold": (execution_cases.SOBEL_CALLBACK, execution_cases.SOBEL_MODULES[0],
                                 Access(image_module="sobel_callback", loop_repeats=[0, 0]))},
    "h65a": {"box_callback": (execution_cases.SHARED_CALLBACK, execution_cases.SOBEL_MODULES[0],
                               Access(image_module="box_callback", shared_bytes=36, byte_shared=True,
                                      loop_repeats=[8, 2, 2, 0, 0]))},
    "h66a": {"create": (device_vectors.CREATE, device_vectors.MODULE, Access(loop_repeats=[1, 2]))},
    "h66b": {"push": (device_vectors.PUSH, device_vectors.MODULE, Access())},
    "h66c": {"pop": (device_vectors.POP, device_vectors.MODULE, Access())},
    "h66d": {"delete": (device_vectors.DELETE, device_vectors.MODULE, Access())},
    "h66e": {"placement": (device_vectors.INT, device_vectors.MODULE, Access(shared_bytes=4136))},
    "h66f": {"complex": (device_vectors.COMPLEX, device_vectors.MODULE,
                          Access(shared_bytes=16424, loop_repeats=[24, 24]))},
    "h67a": {"sobol32": (execution_cases.SOBOL_INIT[32], execution_cases.PI_STEM.format("InlineQ"),
                          Access(loop_repeats=[31]))},
    "h67b": {"sobol64": (execution_cases.SOBOL_INIT[64], execution_cases.PI_STEM.format("InlineQ"),
                          Access(loop_repeats=[31, 3, 3]))},
    "h68a": {"cache_segments": (execution_cases.CACHE_SEGMENT, "0_Introduction_simpleAttributes_simpleAttributes",
                                 CACHE_ACCESS)},
    # One reviewed block per dispatch. H70 adds the compact O3 launches.
    **{f"h69{suffix}": {f"ordered_{kind}{threads}": (
        cooperative.entry(kind, threads), cohorts.REDUCTION, Access(shared_bytes=32768, read_once=True))}
       for suffix, (kind, threads) in zip("abcdefghijk",
           [(kind, t) for t in cooperative.SIZES for kind in "ifd" if (kind, t) != ("d", 1024)], strict=True)},
    "h70a": {"driver32": ("matrixMul_bs32_64bit", cohorts.DRIVER, Access(shared_bytes=8192))},
    "h70b": {"reduce7_d_1024": ("_Z7reduce7IdLj1024ELb1EEvPKT_PS0_j", cohorts.REDUCTION,
                                 Access(shared_bytes=8192, read_once=True))},
    "h70c": {"ordered_d1024": (cooperative.entry("d", 1024), cohorts.REDUCTION,
                                Access(shared_bytes=32768, read_once=True))},
    **{f"h71{s}": {f"draw{bits}": (execution_cases.SOBOL_DRAW[bits], execution_cases.PI_STEM.format("InlineQ"),
                                   Access(shared_bytes=32, read_once=True, loop_repeats=[bits+2, bits+2, 2, 2]))}
       for s, bits in (("a", 32), ("b", 64))},
    **{f"h72{s}": {f"payoff{size*8}": (
        execution_cases.ASIAN_VALUE[kind], execution_cases.ASIAN_STEM,
        Access(shared_bytes=8*size, loop_repeats=[0, 24 if size == 4 else 54, 0, 0, 0, 0, 2]))}
       for s, kind, size in (("a", "f", 4), ("b", "d", 8))},
    "h73a": {"path32": (execution_cases.ASIAN_PATH["f"], execution_cases.ASIAN_STEM,
                         Access(loop_repeats=[24, 24, 0, 0, 24, 0, 0]))},
    "h73b": {"path64": (execution_cases.ASIAN_PATH["d"], execution_cases.ASIAN_STEM,
                         Access(loop_repeats=[55, 108, 110, 2, 0]))},
    "h74a": {"private_atomics": ("_Z12atomicKernelPi", "0_Introduction_systemWideAtomics_systemWideAtomics",
                                 Access(atomic=True, lane_atomic="private", loop_repeats=[22, 24, 25, 25, 24]))},
    "h75a": {"option_moments": (pricing.PRICE, "5_Domain_Specific_MonteCarloMultiGPU_MonteCarlo_kernel",
                                Access(shared_bytes=2048, warp_repeats=pricing.REPEATS))},
    "h76a": {"xorwow_pi": (monte_carlo.PI, "5_Domain_Specific_simpleVulkanMMAP_MonteCarloPi",
                           Access(atomic=True, lane_atomic="pi", loop_repeats=[0, 0, 0, 0, 192, 7, 0]))},
    "h77a": {"newton": (newton.ENTRY, "2_Concepts_and_Techniques_interval_interval",
                        Access(loop_repeats=[0]*69+[1]))},
    "h78a": {"split_tile": (execution_cases.SPLIT_TILE, cohorts.STAGING,
                            Access(shared_bytes=2064, read_once=True, loop_repeats=[0]*9))},
    **{f"h79{suffix}": {label: (name, stem, xorwow_access())}
       for suffix, (label, (name, stem)) in zip("abc", monte_carlo.INITIALIZERS.items(), strict=True)},
    "h80a": {f"estimate{bits}": (name, monte_carlo.INITIALIZERS["pi_init"][1],
                                  Access(shared_bytes=32, loop_repeats=[2, 2]))
             for bits, name in monte_carlo.ESTIMATORS.items()},
    "h81a": {"niederreiter": (quasirandom.GENERATOR, quasirandom.MODULE, Access(loop_repeats=[0])),
             "inverse": (quasirandom.INVERSE, quasirandom.MODULE, Access(read_once=True, loop_repeats=[24, 0, 0, 0, 0]))},
    **{f"h82{suffix}": {f"body{bits}": (name, nbody.MODULE,
                                         Access(shared_bytes=bits, loop_repeats=nbody.repeats(bits)))}
       for suffix, (bits, name) in zip("ab", nbody.BODIES.items(), strict=True)},
    "h83a": {"scalar": (eigen.SMALL, eigen.MODULE+"small", eigen_access(eigen.SMALL)),
             "pair": (eigen.ONE, eigen.MODULE+"large", eigen_access(eigen.ONE))},
    "h84a": {"multi": (eigen.MULTI, eigen.MODULE+"large", eigen_access(eigen.MULTI)),
             "partition": (eigen.PARTITION, eigen.MODULE+"large", eigen_access(eigen.PARTITION))},
    "h85a": {"final": (jacobi.FINAL, jacobi.MODULE, jacobi_access(jacobi.FINAL)),
             "update": (jacobi.UPDATE, jacobi.MODULE, jacobi_access(jacobi.UPDATE))},
    "h86a": {"black_scholes": (pricing.BLACK, pricing.BLACK_MODULE, Access(loop_repeats=[24]*10))},
    "h87a": {"binomial": (pricing.BINOMIAL, pricing.BINOMIAL_MODULE,
                          Access(shared_bytes=516, loop_repeats=[127]))},
    "h88a": {"grid_reduce": (grid_barrier.REDUCTION, grid_barrier.REDUCTION_MODULE,
                             Access(shared_bytes=256, loop_repeats=[1, 0, 0, 0, 0]))},
    "h89a": {"rank_sums": (print_cases.GROUP_ENTRY, print_cases.GROUP_MODULE,
                           Access(print_case="groups", shared_bytes=128, loop_repeats=[4]))},
    "h90a": {"normalize": (grid_barrier.NORMALIZE, grid_barrier.NORMALIZE_MODULE,
                           Access(shared_bytes=272, loop_repeats=grid_barrier.REPEATS))},
    "h91a": {label: (name, marching.MODULE, marching_access(name))
             for label, name in marching.LABELS.items()},
    "h92a": {label: (name, conjugate.module(name), conjugate_access(name))
             for label, name in conjugate.LABELS.items()},
    "h93a": {"dxtc": (dxtc.ENTRY, dxtc.MODULE, Access(shared_bytes=2048, warp_repeats=dxtc.REPEATS))},
    "h94a": {"pipeline": (execution_cases.PIPELINE_TILE, cohorts.STAGING,
                          Access(shared_bytes=8264, read_once=True, warp_repeats=pipeline.REPEATS))},
    **tensor_gemm.cohorts(Access),
}


# Only these paired runs revisit existing entries. Require the same PTX
# and shader with different inputs and outputs, and preserve the first hit.
RECHECKS = {"h46a": "h44a", "h46b": "h44b"}


def manifest(cohort):
    return PINS if cohort == "h02" else RESULTS/f"{cohort}-preflight.jsonl"


def fixtures(directory, cohort="h02"):
    """Reuse the independently computed expected arrays of the M24 corpus checks."""
    cases = COHORTS[cohort]
    if cohort in ("h22a", "h22b", "h22c", "h22d"):
        for label, (name, stem, access) in cases.items():
            path = directory/f"cuda-samples_cpp_{stem}.ptx"
            yield label, name, path, print_cases.PRINTS[label].inputs(), access
        return
    if cohort in ("h16a", "h16b"):
        # Seven modules export the same CUB symbol. Keep the module in the key.
        for label, (name, stem, access) in cases.items():
            path = directory/f"cuda-samples_cpp_{stem}.ptx"
            yield label, name, path, execution_cases.marker_case(), access
        return
    if cohort in ("h20b", "h20c", "h20d", "h20e"):
        # Several modules export identical symbols. Select by full identity.
        index = {name: f"cuda-samples_cpp_{stem}.ptx" for name, stem, _ in cases.values()}
        images = {}

        def image(path, name, case):
            require((path.name, name) not in images, "duplicate image fixture")
            images[path.name, name] = case

        emit_image = execution_cases.workload(directory, index, image)

        def selected(name, *args, **kwargs):
            if name in index:
                emit_image(name, *args, **kwargs)

        execution_cases.sampled_images(selected)
        execution_cases.surface_images(selected)
        execution_cases.complex_product(selected)
        for label, (name, stem, access) in cases.items():
            path = directory/f"cuda-samples_cpp_{stem}.ptx"
            case = images.pop((path.name, name))
            case["grid"] = list(case["grid"])
            yield label, name, path, case, access
        require(not images, "unreviewed image fixture")
        return
    index = {name: f"cuda-samples_cpp_{stem}.ptx" for name, stem, _ in cases.values()}
    generated = {}

    def capture(path, name, case):
        require(name not in generated, f"duplicate fixture {name}")
        require(path == directory/index[name], f"unexpected module for {name}")
        generated[name] = (path, case)

    emit = execution_cases.workload(directory, index, capture)

    def select(name, *args, **kwargs):
        if name in index and kwargs.get("file", index[name]) == index[name]:
            emit(name, *args, **kwargs)

    # Build only the relevant fixture family. The fixed cohort above determines
    # which names, modules and logical limits may proceed to preflight.
    reductions = {
        "h70b": check_samples.reduction_cases,
        "h70c": cooperative.cases,
        "h04a": check_samples.reduction_cases,
        "h04b": check_samples.reduction_cases,
        "h04c": check_samples.reduction_cases,
        "h04d": check_samples.fence_cases,
        "h04e": check_samples.cooperative_cases,
        "h05a": check_samples.reduction_cases,
        "h05b": check_samples.reduction_cases,
        "h05c": check_samples.reduction_cases,
        "h05d": check_samples.fence_cases,
        "h07a": check_samples.reduction_cases,
        "h07b": check_samples.reduction_cases,
        "h07c": check_samples.cooperative_cases,
        **dict.fromkeys((f"h69{s}" for s in "abcdefghijk"), cooperative.cases),
        **dict.fromkeys(("h11a", "h11b", "h11c"), check_samples.fence_cases),
        **dict.fromkeys(("h06a", "h06b", "h06c", "h06d", "h06e"), check_samples.zero_down_cases),
    }
    if cohort in reductions:
        for name, case in reductions[cohort]():
            if name in index:
                # The 64-thread CG fixtures use the CLI default of a single block.
                case.setdefault("grid", [1, 1, 1])
                if cohort.startswith("h11") and "f32_lin" not in case["bufs"]["x"]:
                    continue
                if cohort in ("h05d", "h11c"):
                    # The partial warp reads a full 32-word reduction tile.
                    case["zero_shared"] = True
                capture(directory/index[name], name, case)
    elif cohort in ("h04f", "h08b", "h08c", "h13a"):
        execution_cases.block_sums(select)
    elif cohort == "h08d":
        check_samples.check_half_products(directory, index, capture)
    elif cohort == "h08e":
        for name, file in index.items():
            capture(directory/file, name, check_samples.async_tile_case(name))
    elif cohort in ("h08g", "h21a"):
        check_samples.check_matrix(directory, index, capture, selected=index)
    elif cohort == "h10c":
        name, file = next(iter(index.items()))
        capture(directory/file, name, check_samples.histogram_case())
    elif cohort in ("h12a", "h12b"):
        execution_cases.radix_sums(select)
    elif cohort == "h13b":
        execution_cases.adjacent_differences(select)
    elif cohort == "h14a":
        def first_output(name, params, *args, **kwargs):
            # Paired initializers have a second case with reversed destinations.
            if params[0] != "w":
                select(name, params, *args, **kwargs)
        execution_cases.vectors(first_output)
        execution_cases.memory(select)
    elif cohort in ("h14b", "h14c"):
        execution_cases.sorting_networks(select)
    elif cohort in ("h15a", "h15b", "h15c"):
        execution_cases.scan_initializers(select)
    elif cohort == "h15d":
        execution_cases.thrust_vectors(select)
    elif cohort in ("h17a", "h17b", "h17c"):
        execution_cases.single_tile_scans(select)
    elif cohort in ("h19a", "h19b", "h19c", "h19d"):
        def key_output(name, params, *args, **kwargs):
            if params[1] == "z":
                select(name, params, *args, **kwargs)
        execution_cases.radix_sorts(key_output)
    elif cohort in tensor_gemm.cohorts(Access):
        name, = index
        capture(directory/index[name], name, tensor_gemm.case(name))
    elif cohort == "h93a":
        capture(directory/index[dxtc.ENTRY], dxtc.ENTRY, dxtc.case())
    elif cohort == "h92a":
        for name in conjugate.LABELS.values():
            capture(directory/index[name], name, conjugate.case(name))
    elif cohort == "h91a":
        for name in marching.LABELS.values():
            capture(directory/index[name], name, marching.case(name))
    elif cohort == "h90a":
        capture(directory/index[grid_barrier.NORMALIZE], grid_barrier.NORMALIZE, grid_barrier.normalize())
    elif cohort == "h89a":
        capture(directory/index[print_cases.GROUP_ENTRY], print_cases.GROUP_ENTRY, print_cases.group_case())
    elif cohort == "h88a":
        capture(directory/index[grid_barrier.REDUCTION], grid_barrier.REDUCTION, grid_barrier.reduction())
    elif cohort == "h87a":
        capture(directory/index[pricing.BINOMIAL], pricing.BINOMIAL, pricing.binomial_case())
    elif cohort == "h86a":
        capture(directory/index[pricing.BLACK], pricing.BLACK, pricing.black_case())
    elif cohort == "h85a":
        for name in (jacobi.FINAL, jacobi.UPDATE):
            capture(directory/index[name], name, jacobi.case(name))
    elif cohort == "h84a":
        for name, case in ((eigen.MULTI, eigen.multi()), (eigen.PARTITION, eigen.partition())):
            capture(directory/index[name], name, case)
    elif cohort == "h83a":
        for name, case in ((eigen.SMALL, eigen.small()), (eigen.ONE, eigen.one())):
            capture(directory/index[name], name, case)
    elif cohort.startswith("h82"):
        bits = 32 if cohort == "h82a" else 64
        name = nbody.BODIES[bits]
        capture(directory/index[name], name, nbody.case(bits))
    elif cohort == "h81a":
        for name, case in ((quasirandom.GENERATOR, quasirandom.generate_case()),
                           (quasirandom.INVERSE, quasirandom.inverse_case())):
            capture(directory/index[name], name, case)
    elif cohort == "h80a":
        for bits, name in monte_carlo.ESTIMATORS.items():
            capture(directory/index[name], name, monte_carlo.estimate_case(bits))
    elif cohort.startswith("h79"):
        name, = index
        capture(directory/index[name], name, monte_carlo.init_case())
    elif cohort in ("h78a", "h94a"):
        name, = index
        capture(directory/index[name], name, dict(check_samples.async_tile_case(name), split_barrier="collective"))
    elif cohort == "h77a":
        capture(directory/index[newton.ENTRY], newton.ENTRY, newton.case((0., 2.)))
    elif cohort == "h76a":
        capture(directory/index[monte_carlo.PI], monte_carlo.PI, monte_carlo.pi_case(1))
    elif cohort == "h75a":
        capture(directory/index[pricing.PRICE], pricing.PRICE, pricing.price_case())
    elif cohort == "h74a":
        name = "_Z12atomicKernelPi"
        capture(directory/index[name], name, check_samples.single_lane_atomics())
    elif cohort in ("h73a", "h73b"):
        for name, case in check_samples.asian_paths():
            if name in index:
                capture(directory/index[name], name, case)
    elif cohort in ("h72a", "h72b"):
        execution_cases.asian_payoffs(select)
    elif cohort in ("h71a", "h71b"):
        execution_cases.scratch_and_warps(select)
    elif cohort == "h70a":
        execution_cases.tiles(select)
    elif cohort == "h68a":
        execution_cases.cache_segments(select)
    elif cohort in ("h67a", "h67b"):
        execution_cases.sobol_initializers(select)
    elif cohort in ("h66a", "h66b", "h66c", "h66d", "h66e", "h66f"):
        device_vectors.fixtures(select)
    elif cohort == "h65a":
        execution_cases.shared_callback(select)
    elif cohort == "h64a":
        execution_cases.sobel(select, callback=True)
    elif cohort == "h63a":
        image_math.sinewave(select)
    elif cohort in ("h62a", "h62b", "h62c", "h62d", "h62e"):
        control_cases.fixtures(select)
    elif cohort in ("h61a", "h61b", "h61c"):
        fourier.fixtures(select)
    elif cohort == "h60a":
        image_math.postprocess(select)
    elif cohort == "h60b":
        image_math.spectrum(select)
    elif cohort == "h59a":
        warp_buckets.partition(select)
    elif cohort in ("h58a", "h58b", "h58c"):
        warp_buckets.fixtures(select)
    elif cohort in ("h57a", "h57b"):
        execution_cases.image_scans(select)
    elif cohort in ("h56a", "h56b"):
        name, make_case = ((bindless.MIPMAP, bindless.mipmap) if cohort == "h56a"
                           else (bindless.RENDER, bindless.render))
        capture(directory/index[name], name, make_case())
    elif cohort in ("h55a", "h55b"):
        recursive_filter.fixtures(select)
    elif cohort in ("h54a", "h54b"):
        bitonic.fixtures(select)
    elif cohort in ("h53a", "h53b"):
        video_cases.nvsci(select)
    elif cohort in ("h52a", "h52b"):
        execution_cases.walsh_haar(select)
    elif cohort == "h52c":
        execution_cases.sobol_points(select)
    elif cohort in ("h51a", "h51b", "h51c"):
        texture_cases.fixtures(select)
    elif cohort in ("h50a", "h50b", "h50c"):
        video_cases.fixtures(select)
    elif cohort == "h49a":
        execution_cases.ray_angles(select)
    elif cohort == "h49b":
        denoise.bilateral(select)
    elif cohort == "h48a":
        execution_cases.output_masks(select)
    elif cohort in ("h48b", "h48c"):
        execution_cases.fft_padding(select)
    elif cohort in ("h47a", "h47b"):
        execution_cases.sobel(select)
    elif cohort == "h45a":
        volume.filter_volume(select)
    elif cohort in ("h44a", "h44b", "h46a", "h46b"):
        convolution.fixtures(select, asymmetric=cohort in RECHECKS)
    elif cohort in ("h43a", "h43b", "h43c"):
        volume.render(select)
    elif cohort in ("h42a", "h42b"):
        volume.transfer(select)
    elif cohort in ("h41a", "h41b"):
        bicubic.fixtures(select)
    elif cohort == "h40a":
        optical.derivatives(select)
    elif cohort == "h40b":
        optical.jacobi(select)
    elif cohort in ("h39a", "h39b"):
        optical.resample(select)
    elif cohort in ("h38a", "h38b"):
        execution_cases.mandelbrot(select, refine=True)
    elif cohort in ("h37a", "h37b"):
        execution_cases.mandelbrot(select)
    elif cohort in ("h36a", "h36b"):
        denoise.fixtures(select, full=True)
    elif cohort in ("h35a", "h35b"):
        denoise.fixtures(select)
    elif cohort in ("h34a", "h34b"):
        dct.tiled_fixtures(select)
    elif cohort in ("h33a", "h33b"):
        dct.fixtures(select)
    elif cohort == "h32a":
        execution_cases.remove_cycles(select)
    elif cohort in ("h31a", "h31b", "h31c"):
        execution_cases.box_filters(select)
    elif cohort in ("h30a", "h30b"):
        execution_cases.pi_counts(select)
    elif cohort in ("h29a", "h29b"):
        execution_cases.radix_sweeps(select, paired=False)
    elif cohort in ("h28a", "h28b", "h28c"):
        execution_cases.radix_sweeps(select)
    elif cohort in ("h27a", "h27b", "h27c"):
        execution_cases.tree_sweeps(select)
    elif cohort == "h26a":
        execution_cases.invalidate_loops(select)
    elif cohort == "h26b":
        execution_cases.segmented_prefix(select)
    elif cohort in ("h25a", "h25b"):
        execution_cases.merge_tiles(select)
    elif cohort in ("h24a", "h24b", "h24c"):
        execution_cases.radix_histograms(select)
    elif cohort == "h23a":
        execution_cases.merge_partitions(select)
    elif cohort in ("h23b", "h23c", "h23d"):
        execution_cases.find_reductions(select)
    elif cohort == "h21b":
        check_samples.check_stereo(directory, index, capture)
    elif cohort == "h21c":
        execution_cases.large_parameters(select)
    elif cohort == "h20a":
        for name, sampler, case in check_samples.pitch_images():
            if sampler == ("point" if "Array" in name else "linear"):
                capture(directory/index[name], name, case)
        name = "_Z15transformKernelPfiy"
        capture(directory/index[name], name, check_samples.cube_image())
    elif cohort == "h03b":
        check_samples.check_aligned_types(directory, index, capture)
    else:
        if cohorts.IPC_NAME in index:
            capture(directory/index[cohorts.IPC_NAME], cohorts.IPC_NAME, check_samples.ipc_case())
        for generate in (execution_cases.vectors, execution_cases.memory, execution_cases.tiles,
                         execution_cases.collectives, execution_cases.images):
            generate(select)
        for name, params, bufs, expected in check_samples.cases():
            if name in index:
                # A single read/write per active lane. Longer loops require
                # independent checks for repeated accesses to the same word.
                if name == "_Z9incKernelPiS_ii" and params[-1] != 1:
                    continue
                if cohort == "h09d" and params.index("w") < params.index("z"):
                    continue
                case = check_samples.word_case(name, params, bufs, expected)
                capture(directory/index[name], name, case)
    require(set(generated) == set(index) and len(index) == len(cases), "incomplete cohort")
    for label, (name, _, access) in cases.items():
        path, case = generated[name]
        case.setdefault("grid", [1, 1, 1])
        yield label, name, path, case, access


def manifest_access(access):
    limits = asdict(access)
    # Preserve the reviewed bytes of earlier manifests.
    for field in ("write_masks", "active_bytes", "lane_atomic", "image_module",
                  "loop_repeats", "warp_repeats", "print_case", "cub_layout"):
        if limits[field] is None:
            del limits[field]
    for field in ("masked_reduction", "read_once", "publication", "shared_histogram", "byte_shared",
                  "return_only", "single_tile_scan", "radix_frame", "param_words", "digit_histogram",
                  "two_warp_scan", "radix_sweep", "dct_tile", "half_shared", "denoising", "paired_sum"):
        if not limits[field]:
            del limits[field]
    return limits


def preflight(directory, cli, tmp, cohort="h02"):
    for label, name, path, case, access in fixtures(directory, cohort):
        folder = tmp/label
        folder.mkdir()
        module = path.read_bytes()
        job = guarded.prepare(folder, cli, module, name, case, access)
        _, expected = dynamic_layout(case)
        limits = manifest_access(access)
        row = dict(label=label, file=path.name, entry=name, ptx_sha256=digest(module),
                   case_sha256=digest(encode(case)), expected_sha256=digest(expected),
                   grid=list(case["grid"]), block=list(case["block"]), access=limits,
                   bindings_sha256=digest(encode(job.bindings)), native=job.evidence)
        yield row, job


def records(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def key(row):
    return row["file"], row["entry"]


def check_pins(rows, cohort="h02"):
    require([row["label"] for row in rows] == list(COHORTS[cohort]), "missing or reordered case")
    require(len({key(row) for row in rows}) == len(rows), "duplicate corpus entry")
    require(encode(rows) == encode(records(manifest(cohort))), "reviewed hardware manifest mismatch")


def baseline():
    """Count file/entry pairs, including only CUDA Samples from the historical runs."""
    original = records(RESULTS/"n07-m06-recheck.jsonl")
    orb = records(RESULTS/"h02-orbstack.jsonl")
    require(len(original) == 5 and all(guarded.valid_live(r["live"], 16) for r in original),
            "invalid M06 baseline")
    require(len(orb) == 13 and all(r["backend"] == "orbstack-g13-live" and not r["isolated"]
            and r["ok"] and r["device"]["guards"] and guarded.valid_live(r["native"]["live"], 16)
            and r["output_sha256"] == r["expected_sha256"] for r in orb), "invalid OrbStack baseline")
    entries = {key(row) for row in original + orb if row["file"] != "pointwise.ptx"}
    require(len(entries) == 9, "inconsistent baseline coverage")
    return entries


def verified_steps(rows, cohort, entries, total):
    check_pins([r["reviewed"] for r in rows], cohort)
    steps = []
    prior = records(manifest(RECHECKS[cohort])) if cohort in RECHECKS else None
    if prior is not None:
        require(len(prior) == len(rows), "incomplete recheck")
    for number, row in enumerate(rows):
        pin = row["reviewed"]
        require(row["model"] == MODEL and row["build"] == BUILD and row["ok"] is True
                and guarded.valid_live(row["live"], ITERS)
                and row["arena_sha256"] == pin["native"]["arena_sha256"], "failed live evidence")
        if prior is None:
            require(key(pin) not in entries, "previously counted hardware entry")
            entries.add(key(pin))
        else:
            original = prior[number]
            require(key(pin) in entries and key(pin) == key(original)
                    and pin["ptx_sha256"] == original["ptx_sha256"]
                    and pin["native"]["trace"] == original["native"]["trace"]
                    and pin["case_sha256"] != original["case_sha256"]
                    and pin["expected_sha256"] != original["expected_sha256"], "invalid recheck")
        steps.append(dict(case=pin["label"], verified=len(entries),
                          coverage_pct=round(100*len(entries)/total, 2)))
    return steps


def summarize(rows, cohort="h02"):
    """Revalidate all preceding cohorts before counting any additional entries."""
    total = json.loads(HISTORY.read_text())["entries"]
    entries = baseline()
    for previous in COHORTS:
        if previous == cohort:
            break
        verified_steps(records(RESULTS/f"{previous}-live.jsonl"), previous, entries, total)
    start = len(entries)
    steps = verified_steps(rows, cohort, entries, total)
    return dict(model=MODEL, build=BUILD, entries=total, before=start, after=len(entries),
                delta_pp=round(100*(len(entries)-start)/total, 2), steps=steps,
                timed_replays=len(rows)*ITERS)


def inventory():
    """Reconstruct the pinned file/entry partition entirely from checked-in evidence."""
    history = json.loads(HISTORY.read_text())
    names = sorted(name for step in history["steps"] for name in step["new_g13"])
    total = history["entries"]
    signature = digest("\n".join(names).encode())
    require(len(names) == len(set(names)) == total and signature == history["entry_set_sha256"],
            "incomplete emission history")
    simulation = json.loads((RESULTS/"mitigations.json").read_text())
    latest = simulation[next(reversed(simulation))]
    require(latest["entry_set_sha256"] == signature, "different simulation corpus")
    simulated = {tuple(name.split(":", 1)) for name, flag in zip(names, latest["flags"], strict=True)
                 if int(flag) & 1}
    require(len(simulated) == latest["simulated"], "inconsistent simulation coverage")
    entries = baseline()
    verified = dict.fromkeys(entries, "baseline")
    for cohort in COHORTS:
        rows = records(RESULTS/f"{cohort}-live.jsonl")
        verified_steps(rows, cohort, entries, total)
        for row in rows:
            verified.setdefault(key(row["reviewed"]), cohort)
    require(entries <= simulated, "hardware evidence without a simulated entry")
    # Keep translation units without executable entries visible in the report.
    modules = {"cuda-samples_" + line[:-3].replace("/", "_") + ".ptx":
               dict(hardware={}, simulation_only=[], no_fixture=[])
               for line in (HERE/"samples.txt").read_text().splitlines()}
    for name in names:
        file, entry = name.split(":", 1)
        require(file in modules, "entry outside pinned module list")
        module = modules[file]
        pair = file, entry
        if pair in verified:
            module["hardware"][entry] = verified[pair]
        else:
            module["simulation_only" if pair in simulated else "no_fixture"].append(entry)
    return dict(entries=total, hardware=len(entries), hardware_pct=round(100*len(entries)/total, 2),
                simulation_only=len(simulated-entries), no_fixture=total-len(simulated), modules=modules)


def run_live(jobs, only, cohort="h02"):
    # Check every pin before opening the first device session, even in single-case mode.
    check_pins([row for row, _ in jobs], cohort)
    require(subprocess.check_output(["sysctl", "-n", "hw.model"]).decode().strip() == MODEL
            and subprocess.check_output(["sw_vers", "-buildVersion"]).decode().strip() == BUILD,
            "wrong host profile")
    for row, job in jobs:
        if only and row["label"] != only:
            continue
        print(f"Verifying {row['label']} on {MODEL}", file=sys.stderr, flush=True)
        output, status = job.dispatch(ITERS)
        yield dict(reviewed=row, model=MODEL, build=BUILD, ok=True, live=status,
                   arena_sha256=digest(output))


def check_cohort(directory, cli, output, cohort):
    pin = manifest(cohort)
    actual = output/pin.name
    require(actual.resolve() != pin.resolve(), "use a separate diagnostics directory")
    with tempfile.TemporaryDirectory() as tmp, actual.open("w") as stream:
        for row, _ in preflight(directory, cli, Path(tmp), cohort):
            print(json.dumps(row, sort_keys=True), file=stream)
    require(actual.read_bytes() == pin.read_bytes(), f"{cohort} preflight differs from {pin}")


def check_preflights(directory, cli, output):
    """Reuse workers across cohorts. Only offline preflights may run concurrently."""
    from functools import partial
    from multiprocessing import Pool

    output.mkdir(parents=True, exist_ok=True)
    check = partial(check_cohort, directory, cli, output)
    with Pool(3) as pool:
        for i, _ in enumerate(pool.imap_unordered(check, COHORTS), 1):
            if i % 25 == 0 or i == len(COHORTS):
                print(f"Verified {i}/{len(COHORTS)} offline manifests", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?")
    parser.add_argument("--cli", type=Path, default=Path("target/release/fabimacptx"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--live", action="store_true", help="approved dedicated Mac only")
    mode.add_argument("--summary", type=Path, help="check a full live report without launching")
    mode.add_argument("--inventory", action="store_true", help="list hardware and remaining entries offline")
    mode.add_argument("--check-preflights", type=Path, metavar="OUT",
                      help="compare every offline cohort byte for byte with the reviewed manifests")
    mode.add_argument("--list-cohorts", action="store_true", help="print cohort names in qualification order")
    parser.add_argument("--cohort", choices=COHORTS, default="h02")
    parser.add_argument("--only", help="one reviewed hardware launch")
    args = parser.parse_args()
    if args.only and args.only not in COHORTS[args.cohort]:
        parser.error("unknown case in this cohort")
    if args.only and not args.live:
        parser.error("--only requires --live")
    if args.list_cohorts:
        print(*COHORTS, sep="\n")
        return
    if args.inventory:
        print(json.dumps(inventory(), indent=2))
        return
    if args.summary:
        print(json.dumps(summarize(records(args.summary), args.cohort), sort_keys=True, indent=2))
        return
    if not args.directory:
        parser.error("provide the pinned PTX directory")
    if args.check_preflights:
        return check_preflights(args.directory, args.cli, args.check_preflights)
    with tempfile.TemporaryDirectory() as tmp:
        jobs = list(preflight(args.directory, args.cli, Path(tmp), args.cohort))
        rows = run_live(jobs, args.only, args.cohort) if args.live else (r for r, _ in jobs)
        for row in rows:
            print(json.dumps(row, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
