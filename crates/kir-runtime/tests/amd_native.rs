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

    let cdna4 = AmdCompiler::mi350x(128);
    let profiles = cdna4.capability_stages();
    assert_eq!(profiles.device.name, "amd-gfx950-device");
    assert_eq!(profiles.compiler.name, "amd-gfx950-compiler");
    assert_eq!(profiles.device.max_shared_bytes, 160 * 1024);
    assert_eq!(profiles.compiler.physical_width, 64);
    assert_eq!(profiles.compiler.max_shared_bytes, 0);
    assert!(profiles.qualified.is_none());
    assert!(!cdna4.capabilities().hardware);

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
    let mi350x = AmdCompiler::mi350x(128);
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
        ("mi350x u32 copy", mi350x, &copy_vk, true),
        ("mi300x f32 double", mi300x, &fp_vk, false),
        ("mi350x f32 double", mi350x, &fp_vk, false),
        ("mi300x self copy", mi300x, &self_vk, false),
        ("mi350x self copy", mi350x, &self_vk, false),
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
        ("mi350x logical32", mi350x, plan32, true),
        ("mi300x wave32 mismatch", mi300x, plan_w32, false),
        ("mi350x wave32 mismatch", mi350x, plan_w32, false),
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
    check_compiler(AmdCompiler::mi300x(128));
    check_compiler(AmdCompiler::mi350x(128));
}

fn check_compiler(compiler: AmdCompiler) {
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

#[test]
fn explicit_buffer_geometry_selects_physical_workgroups() {
    let compiler = AmdCompiler::mi350x(128);
    let mut b = KernelBuilder::new("accumulate");
    let x = b.input::<u32>("x");
    let y = b.inout::<u32>("y");
    let i = b.global_id_x_i32();
    let v = b.load(x, i);
    let old = b.load(y, i);
    let sum = b.add(old, v);
    b.store(y, i, sum);
    let vk = b.finish().expect("builder");
    for optimize in [false, true] {
        let options = CompileOptions {
            optimize,
            contract: false,
        };
        let (a, g) = compiler
            .compile_for_u32_launch(&vk, options, 1024, 16)
            .expect("plan");
        assert_eq!(g, if optimize { 2 } else { 8 });
        let (y, _) =
            kir_runtime::amd::simulate_two_buffer_inout_u32(&a, g, &[u32::MAX; 1024], &[3; 1024])
                .expect("simulate");
        assert_eq!(y, vec![2; 1024]);
    }
}

#[test]
fn fp64_schedule_selection_keeps_physical_grid_and_abi_consistent() {
    use kir_runtime::amd::{Fp64Plan as P, Fp64Schedule as S};
    let cc = AmdCompiler::mi350x(128);
    for (n, tile, pipeline, grid) in [
        (512, 2, false, 512),
        (1024, 2, false, 2048),
        (2048, 8, true, 512),
    ] {
        let p = cc.compile_fp64_auto(P::Dgemm { n }).expect("compile");
        assert_eq!(p.schedule(), S::Matrix { tile, pipeline });
        let words = n as usize * n as usize;
        assert_eq!(p.grid(2 * words, words).expect("grid"), grid);
        assert!(p.artifact().contract().grid_for_u32(words, 16).is_err());
        assert_eq!(p.artifact().report().spill_count, 0);
    }
    for (steps, unroll) in [(1024, 16), (12, 4), (7, 1)] {
        let p = cc
            .compile_fp64_auto(P::FmaChains { chains: 16, steps })
            .expect("compile");
        assert_eq!(
            p.schedule(),
            S::Chains {
                unroll,
                interleave: true
            }
        );
    }
    assert!(
        cc.compile_fp64_auto(P::FmaChains {
            chains: 16,
            steps: 0
        })
        .is_err()
    );
    let p = cc.compile_fp64_auto(P::Heat1d).expect("heat");
    assert_eq!(p.grid(130, 128).expect("grid"), 1);
    assert!(p.grid(128, 128).is_err());
    assert!(p.grid(usize::MAX, usize::MAX).is_err());
    let fallback = AmdCompiler::mi300x(128)
        .compile_fp64_auto(P::Dgemm { n: 512 })
        .expect("fallback");
    assert_eq!(
        fallback.schedule(),
        S::Matrix {
            tile: 1,
            pipeline: false
        }
    );
}

#[test]
fn cooperative_matrix_auto_selects_the_measured_physical_grid() {
    use kir_runtime::amd::{MatrixInput as T, MatrixPlan, MatrixSchedule as S};
    let cc = AmdCompiler::mi350x(128);
    for (n, block, schedule) in [
        (
            512,
            128,
            S::Burst {
                tiles: 1,
                fragments: 8,
            },
        ),
        (
            1024,
            64,
            S::Burst {
                tiles: 2,
                fragments: 8,
            },
        ),
        (
            2048,
            64,
            S::Wave {
                tiles: 4,
                depth: 8,
                prefetch: true,
            },
        ),
    ] {
        let plan = MatrixPlan { n, input: T::F64 };
        let p = cc.compile_matrix_auto(plan).expect("profile");
        assert_eq!(p.schedule(), schedule);
        assert_eq!(p.artifact().contract().block_x, block);
        let (x, y) = plan.byte_lengths().expect("shape");
        assert_eq!(p.grid(x, y).expect("grid"), 1024 * 64 / block);
        assert!(p.artifact().contract().grid_for_u32(y / 4, 16).is_err());
        let explicit = AmdCompiler::mi350x(block)
            .compile_matrix(plan, schedule)
            .expect("explicit");
        assert_eq!(
            p.artifact().hsaco_bytes(),
            explicit.artifact().hsaco_bytes()
        );
    }
    let small = MatrixPlan {
        n: 16,
        input: T::Bf16,
    };
    let p = cc.compile_matrix_auto(small).expect("fallback");
    assert_eq!(p.grid(1024, 1024).expect("grid"), 1);
    assert_eq!(p.artifact().contract().block_x, 64);
    assert!(
        AmdCompiler::mi300x(128)
            .compile_matrix(small, S::SharedMfma)
            .is_err()
    );
}

#[test]
fn specialized_compiler_binds_grid_and_rejects_cross_block_writes()
-> Result<(), Box<dyn std::error::Error>> {
    use kir::interp::{Launch, pack_params};
    let src = include_str!("../../../examples/kir/vec_add.kir");
    let module: kir::ir::Module = src.parse()?;
    let k = &module.kernels[0];
    let launch = Launch {
        block: [8, 1, 1],
        grid: [2, 1, 1],
        ..Launch::default()
    };
    let params = pack_params(k, &[0, 64, 128])?;
    let buffers = [(0, 64), (64, 64), (128, 64)];
    let compiler = AmdCompiler::mi350x(8);
    let p = compiler.compile_general_for_launch(k, launch, &params, &buffers)?;
    assert_eq!(p.required_grid(), Some([2, 1, 1]));
    assert_eq!(compiler.compile_general(k)?.required_grid(), None);
    let mut arena = vec![0; 192];
    assert!(p.simulate([1; 3], &params, &mut arena, &buffers).is_err());
    p.simulate(launch.grid, &params, &mut arena, &buffers)?;
    assert!(
        AmdCompiler::mi350x(16)
            .compile_general_for_launch(k, launch, &params, &buffers)
            .is_err()
    );
    let race: kir::ir::Module = src.replace("special ctaid.x", "const 0x0").parse()?;
    let err = compiler
        .compile_general_for_launch(&race.kernels[0], launch, &params, &buffers)
        .expect_err("overlapping CTA stores");
    assert!(err.to_string().contains("cross-lane"));
    Ok(())
}

#[test]
fn packed_pointwise_preserves_independent_f32_values_and_fusion() {
    use kir_runtime::amd::{F32Schedule as S, simulate_pointwise_f32};
    let mut b = KernelBuilder::new("fp32");
    let x = b.input::<f32>("x");
    let y = b.inout::<f32>("y");
    let i = b.global_id_x_i32();
    let a = b.load(x, i);
    let v = b.load(y, i);
    let r = b.fma(a, v, a);
    let m = b.mul(r, v);
    let sum = b.add(m, a);
    b.store(y, i, sum);
    let k = b.finish().expect("verified");
    let c = AmdCompiler::mi350x(128);
    let input = (0..1024)
        .map(|i| (i as f32 - 392.0) / 29.0)
        .collect::<Vec<_>>();
    let init = (0..1024)
        .map(|i| (i % 31) as f32 / 7.0 - 2.0)
        .collect::<Vec<_>>();
    let expected = input
        .iter()
        .zip(&init)
        .map(|(&x, &y)| (x.mul_add(y, x) * y + x).to_bits())
        .collect::<Vec<_>>();
    for s in [S::Scalar, S::Wide, S::Packed] {
        let (art, grid) = c.compile_for_f32_launch(&k, 1024, 16, s).expect("compile");
        assert_eq!(grid, if s == S::Scalar { 8 } else { 2 });
        assert!(art.contract().grid_for_u32(1024, 16).is_err());
        let (got, _) = simulate_pointwise_f32(&art, &input, &init).expect("execute");
        assert_eq!(
            got.into_iter().map(f32::to_bits).collect::<Vec<_>>(),
            expected
        );
        assert!(simulate_pointwise_f32(&art, &input[1..], &init).is_err());
        if s == S::Packed {
            let info = art.hsaco_info();
            let code = amd_isa::decode_program(
                art.target().arch(),
                &art.hsaco_bytes()[info.code_file_offset..info.code_file_offset + info.code_bytes],
            )
            .expect("decode");
            assert_eq!(
                code.iter()
                    .filter(|i| matches!(i, amd_isa::AmdInst::PackedF32 { .. }))
                    .count(),
                6
            );
            let mut bad = code.clone();
            let wait = bad
                .iter()
                .position(|i| matches!(i,amd_isa::AmdInst::SWaitCnt(w) if w.vmcnt==Some(0)))
                .expect("loads");
            bad.remove(wait);
            assert!(amd_codegen::verify_hazards(art.target(), &art.contract().abi, &bad).is_err());
        }
    }
    for (elements, alignment) in [(0, 16), (256, 16), (512, 8), (512, 24)] {
        assert!(
            c.compile_for_f32_launch(&k, elements, alignment, S::Packed)
                .is_err()
        );
    }
    assert!(
        AmdCompiler::mi300x(128)
            .compile_for_f32_launch(&k, 1024, 16, S::Packed)
            .is_err()
    );
}

#[test]
fn fused_fp32_launch_preserves_order_liveness_and_rounding() {
    use kir_runtime::amd::{F32Schedule as S, simulate_pointwise_f32};
    let c = AmdCompiler::mi350x(128);
    let stage = |op| {
        let mut b = KernelBuilder::new(format!("op{op}"));
        let x = b.input::<f32>("x");
        let y = b.inout::<f32>("y");
        let i = b.global_id_x_i32();
        let a = b.load(x, i);
        let v = b.load(y, i);
        let z = match op {
            0 => b.mul(a, v),
            1 => b.add(a, v),
            _ => {
                let m = b.mul(a, v);
                let r = b.add(m, m);
                b.fma(m, a, r)
            }
        };
        b.store(y, i, z);
        b.finish().expect("pointwise")
    };
    let (a, b, d) = (stage(0), stage(1), stage(2));
    let xs = (0..1024)
        .map(|i| (i % 37) as f32 / 47.0 - 0.5)
        .collect::<Vec<_>>();
    let ys = (0..1024)
        .map(|i| (i % 31) as f32 / 7.0 - 1.0)
        .collect::<Vec<_>>();
    let chain = [&a, &b, &d].repeat(12);
    for mode in [S::Scalar, S::Wide, S::Packed] {
        let (obj, grid) = c
            .compile_fused_f32_launch(&chain, 1024, 16, mode)
            .expect("fused");
        assert_eq!(grid, if mode == S::Scalar { 8 } else { 2 });
        assert!(obj.report().vgpr_count <= 20);
        let (result, _) = simulate_pointwise_f32(&obj, &xs, &ys).expect("sim");
        for ((&x, &y), got) in xs.iter().zip(&ys).zip(result) {
            let expected = (0..12).fold(y, |v, _| {
                let m = x * (x + x * v);
                m.mul_add(x, m + m)
            });
            assert_eq!(expected.to_bits(), got.to_bits());
        }
    }
    assert!(
        c.compile_fused_f32_launch(&[], 1024, 16, S::Packed)
            .is_err()
    );
    assert!(
        c.compile_fused_f32_launch(&chain, 1024, 8, S::Packed)
            .is_err()
    );
    assert!(
        c.compile_fused_f32_launch(&chain, 1000, 16, S::Packed)
            .is_err()
    );
    assert!(
        AmdCompiler::mi300x(128)
            .compile_fused_f32_launch(&chain, 1024, 16, S::Packed)
            .is_err()
    );
}
