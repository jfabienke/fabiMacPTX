// SPDX-License-Identifier: MIT OR Apache-2.0
//! Offline end-to-end integration tests for `kir_runtime::amd::AmdCompiler`.

use kir_runtime::amd::{AmdCompiler, simulate_minimal_exit, simulate_two_buffer_u32};
use kir_runtime::cross::SumStrategy;
use kir_runtime::{Backend, CompileOptions, Error, KernelBuilder, SubgroupSum, SubgroupWidth};

#[test]
fn amd_compiler_capabilities_and_target_profiles_are_explicit() {
    let mi300x = AmdCompiler::mi300x(128);
    let caps = mi300x.capabilities();
    assert!(!caps.hardware);
    assert!(!caps.accepts_raw_imports);
    assert_eq!(caps.logical_warp_size, 32);
    assert_eq!(caps.max_block_x, 1024);

    // AMD-R10: Distinguish physical device, implemented compiler, and hardware-qualified profiles.
    let stages = mi300x.capability_stages();
    assert_eq!(stages.device.name, "amd-gfx942-device");
    assert_eq!(stages.device.physical_width, 64);
    assert_eq!(stages.device.max_shared_bytes, 64 * 1024);
    assert!(stages.device.fused_f32);

    assert_eq!(stages.compiler.name, "amd-gfx942-compiler");
    assert_eq!(stages.compiler.physical_width, 64);
    assert_eq!(stages.compiler.max_shared_bytes, 0);
    assert!(!stages.compiler.fused_f32);
    assert!(!stages.compiler.workgroup_barrier);
    assert_eq!(stages.compiler.max_parameter_bytes, 16);
    assert!(stages.qualified.is_none());
    assert_eq!(mi300x.target_environment(), stages.compiler);

    let w32 = AmdCompiler::rx9070xt_wave32(128);
    let w32_stages = w32.capability_stages();
    assert_eq!(w32_stages.device.name, "amd-gfx1201-w32-device");
    assert_eq!(w32_stages.device.physical_width, 32);
    assert_eq!(w32_stages.compiler.name, "amd-gfx1201-w32-compiler");
    assert_eq!(w32_stages.compiler.max_threads, 0);
    // AMD-R13: Backend::capabilities() agrees with compiler_profile() on RDNA4.
    assert_eq!(
        w32.capabilities().max_block_x,
        w32_stages.compiler.max_threads
    );
    assert_eq!(
        w32.capabilities().max_parameter_bytes,
        Some(w32_stages.compiler.max_parameter_bytes)
    );
    assert!(w32_stages.qualified.is_none());

    let w64 = AmdCompiler::rx9070xt_wave64(128);
    let w64_stages = w64.capability_stages();
    assert_eq!(w64_stages.device.name, "amd-gfx1201-w64-device");
    assert_eq!(w64_stages.device.physical_width, 64);
    assert_eq!(w64_stages.compiler.max_threads, 0);
    assert_eq!(w64.capabilities().max_block_x, 0);
    assert!(w64_stages.qualified.is_none());
}

#[test]
fn amd_assessment_agrees_with_compilation_across_admitted_and_rejected_kernels() {
    let mi300x = AmdCompiler::mi300x(128);
    let rdna4 = AmdCompiler::rx9070xt_wave32(128);
    let opts = CompileOptions::default();

    // 1. Admitted u32 copy -> assess_kernel == true, compile == Ok.
    let mut cb = KernelBuilder::new("u32_copy");
    let x = cb.input::<u32>("x");
    let y = cb.inout::<u32>("y");
    let i = cb.global_id_x_i32();
    let v = cb.load(x, i);
    cb.store(y, i, v);
    let copy_vk = cb.finish().expect("copy");

    // 2. AMD-R13 reproduction: FP32 `y[i] = x[i] + x[i]` -> BOTH assess_kernel AND compile reject!
    let mut fb = KernelBuilder::new("f32_double");
    let fx = fb.input::<f32>("x");
    let fy = fb.inout::<f32>("y");
    let fi = fb.global_id_x_i32();
    let fv = fb.load(fx, fi);
    let sum = fb.add(fv, fv);
    fb.store(fy, fi, sum);
    let fp_vk = fb.finish().expect("fp");

    // 3. Self-copy `y[i] = y[i]` -> BOTH reject!
    let mut sb = KernelBuilder::new("self_copy");
    let _sx = sb.input::<u32>("x");
    let sy = sb.inout::<u32>("y");
    let si = sb.global_id_x_i32();
    let sv = sb.load(sy, si);
    sb.store(sy, si, sv);
    let self_vk = sb.finish().expect("self");

    for (label, compiler, vk, expect_supported) in [
        ("mi300x u32 copy", mi300x, &copy_vk, true),
        ("mi300x f32 double", mi300x, &fp_vk, false),
        ("mi300x self copy", mi300x, &self_vk, false),
        ("rdna4 u32 copy", rdna4, &copy_vk, false),
        ("rdna4 f32 double", rdna4, &fp_vk, false),
    ] {
        let assess = compiler.assess_kernel(vk, opts);
        let compile = compiler.compile(vk, opts);
        assert_eq!(
            assess.supported(),
            expect_supported,
            "{label}: assess_kernel disagreed with expected"
        );
        assert_eq!(
            assess.supported(),
            compile.is_ok(),
            "{label}: assess_kernel ({assess:?}) disagreed with compile ({:?})",
            compile.err()
        );
    }

    // Structured sum plans: assess_sum MUST agree with compile_sum across targets/widths.
    let plan32 = SubgroupSum::plan(SubgroupWidth::Logical32, 64, 128).expect("plan32");
    let plan_w32 = SubgroupSum::plan(SubgroupWidth::Native, 32, 128).expect("plan_w32");
    for (label, compiler, plan, expect_supported) in [
        ("mi300x logical32", mi300x, plan32, true),
        ("mi300x wave32 mismatch", mi300x, plan_w32, false),
        ("rdna4 deferred", rdna4, plan_w32, false),
    ] {
        let assess = compiler.assess_sum(plan, opts);
        let compile = compiler.compile_sum(plan, SumStrategy::Butterfly, opts);
        assert_eq!(assess.supported(), expect_supported, "{label}");
        assert_eq!(assess.supported(), compile.is_ok(), "{label}");
    }
}

#[test]
fn amd_compiler_compiles_and_simulates_copy_and_all_four_sums_offline() {
    let compiler = AmdCompiler::mi300x(128);

    // 1. Minimal exit.
    let exit_art = compiler.compile_minimal_exit().expect("exit");
    let rep = simulate_minimal_exit(&exit_art, 1).expect("sim exit");
    assert_eq!(rep.waves_executed, 2);

    // 2. Typed copy via `Backend::compile` (both unoptimized and optimized!).
    let mut b = KernelBuilder::new("u32_copy");
    let x = b.input::<u32>("x");
    let y = b.inout::<u32>("y");
    let i = b.global_id_x_i32();
    let v = b.load(x, i);
    b.store(y, i, v);
    let copy_vk = b.finish().expect("verify copy");

    for optimize in [false, true] {
        let art = compiler
            .compile(
                &copy_vk,
                CompileOptions {
                    optimize,
                    contract: false,
                },
            )
            .expect("compile copy");
        let input: Vec<u32> = (0..128).map(|k| k * 3 + 7).collect();
        let (got, _) = simulate_two_buffer_u32(&art, 1, &input, 128).expect("sim copy");
        assert_eq!(got, input);
    }

    // 3. Explicit contraction rejected fail-closed.
    let err = compiler
        .compile(
            &copy_vk,
            CompileOptions {
                optimize: true,
                contract: true,
            },
        )
        .expect_err("contract must be rejected");
    assert!(matches!(err, Error::Unsupported(_)));

    // 4. All 4 structured SubgroupSum variants via `compile_sum`.
    let lane_in: Vec<u32> = (0..128).map(|i| i % 64).collect();
    for (width, exp0, exp32) in [
        (SubgroupWidth::Logical32, 496u32, 1520u32),
        (SubgroupWidth::Native, 2016u32, 2016u32),
    ] {
        let plan = SubgroupSum::plan(width, 64, 128).expect("plan");
        for strategy in [SumStrategy::ReadLane, SumStrategy::Butterfly] {
            let art = compiler
                .compile_sum(plan, strategy, CompileOptions::default())
                .expect("compile_sum");
            let (got, _) = simulate_two_buffer_u32(&art, 1, &lane_in, 128).expect("sim sum");
            assert_eq!(got[0], exp0);
            assert_eq!(got[31], exp0);
            assert_eq!(got[32], exp32);
            assert_eq!(got[63], exp32);
        }
    }
}
