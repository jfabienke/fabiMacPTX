use kir::ir::{Alu, Module, Op};
use kir_runtime::cross::{CrossCompiler, ObjectTarget};
use kir_runtime::{
    Argument, Backend, Binding, CompileOptions, Device, Dtype, Error, FloatMode, KernelBuilder,
    Target, VerifiedKernel, launch_1d,
};

fn saxpy(fused: bool) -> VerifiedKernel {
    let mut k = KernelBuilder::new("saxpy");
    let n = k.scalar::<i32>("n");
    let a = k.scalar::<f32>("alpha");
    let x = k.input::<f32>("x");
    let y = k.inout::<f32>("y");
    let i = k.global_id_x_i32();
    k.return_if_ge(i, n);
    let u = k.load(x, i);
    let v = k.load(y, i);
    let z = if fused {
        k.fma(a, u, v)
    } else {
        let product = k.mul(a, u);
        k.add(product, v)
    };
    k.store(y, i, z);
    k.finish().expect("valid saxpy")
}

fn vector() -> VerifiedKernel {
    let mut k = KernelBuilder::new("vector");
    let x = k.input::<f32>("x");
    let y = k.input::<f32>("y");
    let z = k.inout::<f32>("z");
    let i = k.global_id_x_i32();
    let a = k.load(x, i);
    let b = k.load(y, i);
    let sum = k.add(a, b);
    k.store(z, i, sum);
    k.finish().expect("valid vector add")
}

#[test]
fn verified_builder_and_textual_saxpy_have_matching_requirements() {
    let kernel = saxpy(true);
    let native = kernel.requirements(FloatMode::G13);
    let roundtrip: Module = kernel.module().to_string().parse().expect("text KIR");
    let raw = roundtrip.kernels[0]
        .requirements(FloatMode::G13)
        .expect("raw KIR");
    let target = kir_runtime::capability::TargetEnvironment::g13();
    assert_eq!(native.operations(), raw.operations());
    assert!(target.assess(&native, Some(launch_1d(2, 8))).supported());
}

#[test]
fn guarded_launch_reuses_code_and_buffers() {
    let program = saxpy(true);
    let inputs: Vec<_> = (0..16).map(|i| i as f32).collect();
    for target in [Target::Cpu(FloatMode::G13), Target::G13Simulator] {
        let d = Device::new(target);
        let exe = d.compile(&program, Default::default()).expect("compile");
        let hit = d.compile(&saxpy(true), Default::default()).expect("cached");
        assert!(hit.shares_code_with(&exe));
        let other = d
            .compile(
                &program,
                CompileOptions {
                    optimize: false,
                    contract: false,
                },
            )
            .expect("O0");
        assert!(!other.shares_code_with(&exe));
        assert_eq!(d.cached_kernels(), 2);
        d.clear_cache();
        let x = d.buffer_from(&inputs);
        let mut y = d.buffer_from(&[1_f32; 16]);
        for (run, e) in [&exe, &hit, &other].into_iter().enumerate() {
            let r = e
                .launch(
                    launch_1d(2, 8),
                    &mut [
                        Argument::scalar(12_i32),
                        Argument::scalar(2_f32),
                        x.input(),
                        y.inout(),
                    ],
                )
                .expect("launch");
            assert_eq!(r.simulator_checked, target == Target::G13Simulator);
            assert!(!r.hardware_checked);
            assert_eq!(x.read(), inputs);
            for (i, v) in y.read().iter().enumerate() {
                assert_eq!(
                    *v,
                    if i < 12 {
                        1. + (i * (run + 1) * 2) as f32
                    } else {
                        1.
                    }
                );
            }
        }
        y.write(&[1.; 16]).expect("reset");
        assert_eq!(y.read(), vec![1.; 16]);
    }
}

#[test]
fn invalid_arguments_are_transactional() {
    let d = Device::new(Target::G13Simulator);
    let e = d
        .compile(&saxpy(true), Default::default())
        .expect("compile");
    let x = d.buffer_from(&[2_f32; 4]);
    let foreign = Device::new(Target::G13Simulator).buffer_from(&[3_f32; 4]);
    let mut y = d.buffer_from(&[4_f32; 4]);
    for (n, v) in [(-1, &x), (5, &x), (4, &foreign)] {
        assert!(
            e.launch(
                launch_1d(1, 8),
                &mut [
                    Argument::scalar(n),
                    Argument::scalar(2_f32),
                    v.input(),
                    y.inout()
                ]
            )
            .is_err()
        );
    }
    assert!(
        e.launch(
            launch_1d(1, 8),
            &mut [
                Argument::scalar(4_u32),
                Argument::scalar(2_f32),
                x.input(),
                y.inout()
            ]
        )
        .is_err()
    );
    assert!(
        e.launch(
            launch_1d(1, 8),
            &mut [
                Argument::scalar(4_i32),
                Argument::scalar(2_f32),
                x.input(),
                y.input()
            ]
        )
        .is_err()
    );
    for grid in [
        launch_1d(u32::MAX, 256),
        launch_1d(1, 1025),
        launch_1d(0, 8),
    ] {
        assert!(
            e.launch(
                grid,
                &mut [
                    Argument::scalar(4_i32),
                    Argument::scalar(2_f32),
                    x.input(),
                    y.inout()
                ]
            )
            .is_err()
        );
    }
    assert_eq!(y.read(), [4.; 4]);
}

#[test]
fn verified_import_preserves_static_data_and_rejects_bad_signatures() {
    let src = "kir 1\nkernel static 0 0 8\nparam out i64 0 8\ndata global init 0 4 4 2a000000\nblock ^0\n  %0:i64 = const 0x0\n  %1:ptr.param = address %0\n  %2:i64 = load gpu relaxed %1\n  %3:ptr.global = address %0\n  %4:i32 = load gpu relaxed %3\n  %5:ptr.global = address %2\n  = store gpu relaxed %5 %4\n  ret\nend\n";
    let m = src.parse::<Module>().expect("parse");
    assert!(
        VerifiedKernel::import(m.clone(), "static", vec![Binding::Scalar(Dtype::I32)]).is_err()
    );
    let k = VerifiedKernel::import(m, "static", vec![Binding::InOut(Dtype::U32)]).expect("import");
    let cpu = Device::new(Target::Cpu(FloatMode::Ptx));
    let mut v = cpu.buffer_from(&[0_u32]);
    cpu.compile(&k, Default::default())
        .expect("compile")
        .launch(launch_1d(1, 1), &mut [v.inout()])
        .expect("run");
    assert_eq!(v.read(), [42]);
    assert!(matches!(
        Device::new(Target::G13Simulator).compile(&k, Default::default()),
        Err(Error::Unsupported(_))
    ));
}

#[test]
fn optimizer_preserves_strict_rounding_and_fuses_only_by_request() {
    let k = saxpy(false);
    let strict = k.optimized(false).expect("strict");
    let fused = k.optimized(true).expect("contract");
    let count = |p: &VerifiedKernel| p.kernel().blocks.iter().flat_map(|b| &b.insts).count();
    let has_fma = |p: &VerifiedKernel| {
        p.kernel()
            .blocks
            .iter()
            .flat_map(|b| &b.insts)
            .any(|i| matches!(i.op, Op::Alu { kind: Alu::Fma, .. }))
    };
    assert!(count(&strict) < count(&k));
    assert!(!has_fma(&strict));
    assert!(has_fma(&fused));
    let d = Device::new(Target::G13Simulator);
    let x = d.buffer_from(&[f32::from_bits(0x3f7ffffe)]);
    for contract in [false, true] {
        let mut y = d.buffer_from(&[-1_f32]);
        let exe = d
            .compile(
                &k,
                CompileOptions {
                    optimize: true,
                    contract,
                },
            )
            .expect("compile");
        exe.launch(
            launch_1d(1, 1),
            &mut [
                Argument::scalar(1_i32),
                Argument::scalar(f32::from_bits(0x3f800001)),
                x.input(),
                y.inout(),
            ],
        )
        .expect("run");
        assert_eq!(y.read()[0] != 0., contract);
    }
}

#[test]
fn builder_rejects_cross_kernel_values_and_late_guards() {
    let mut a = KernelBuilder::new("a");
    let mut b = KernelBuilder::new("b");
    let x = a.constant(1_u32);
    let y = b.constant(1_u32);
    b.add(x, y);
    assert!(b.finish().is_err());
    let i = a.global_id_x_i32();
    let z = a.input::<f32>("z");
    a.load(z, i);
    let n = a.scalar::<i32>("n");
    a.return_if_ge(i, n);
    assert!(a.finish().is_err());
}

#[test]
fn specialization_and_integer_execution() {
    let d = Device::new(Target::G13Simulator);
    for c in [2_u32, 3, 2] {
        let mut k = KernelBuilder::new("offset");
        let y = k.inout::<u32>("y");
        let i = k.global_id_x_i32();
        let a = k.load(y, i);
        let b = k.constant(c);
        let z = k.add(a, b);
        k.store(y, i, z);
        let exe = d
            .compile(&k.finish().expect("finish"), Default::default())
            .expect("compile");
        let mut y = d.buffer_from(&[u32::MAX, 1]);
        exe.launch(launch_1d(1, 2), &mut [y.inout()])
            .expect("launch");
        assert_eq!(y.read(), [c - 1, c + 1]);
    }
    assert_eq!(d.cached_kernels(), 2);
}

#[test]
fn subgroup_objects_require_matching_target_wave_and_launch() {
    use kir_runtime::cross::SumStrategy;
    use kir_runtime::{SubgroupSum, SubgroupWidth};
    let plan = SubgroupSum::plan(SubgroupWidth::Native, 64, 128).expect("plan");
    for (target, block_x) in [
        (ObjectTarget::AmdGfx1100, 128),
        (ObjectTarget::AmdGfx90a, 64),
        (ObjectTarget::SpirvOpenCl64, 128),
    ] {
        let backend = CrossCompiler {
            target,
            block_x,
            clang: Default::default(),
        };
        assert!(matches!(
            backend.compile_sum(plan, SumStrategy::ReadLane, Default::default()),
            Err(kir_runtime::Error::Unsupported(_))
        ));
    }
}

#[test]
fn cross_compile_pointwise_objects() {
    for target in [
        ObjectTarget::AmdGfx1100,
        ObjectTarget::AmdGfx90a,
        ObjectTarget::SpirvOpenCl64,
    ] {
        let path = std::env::var_os("KIR_CLANG");
        let backend = CrossCompiler {
            target,
            block_x: 64,
            clang: path.clone().unwrap_or_default().into(),
        };
        for k in [saxpy(true), vector()] {
            let src = backend
                .source(&k, Default::default())
                .expect("portable source");
            assert!(src.contains("kir_main") && src.contains("reqd_work_group_size(64,1,1)"));
            if path.is_some() {
                let obj = backend
                    .compile(&k, Default::default())
                    .expect("cross compilation");
                assert!(obj.bytes.len() > 64);
                println!("{target:?} {} {} bytes", k.kernel().name, obj.bytes.len());
            }
        }
    }
}

#[test]
fn fused_saxpy_forwards_the_intermediate_and_preserves_inactive_lanes() {
    let first = saxpy(true);
    assert!(first.then(&vector()).is_err());
    let fused = first.then(&first).expect("fuse");
    assert_eq!(
        fused
            .kernel()
            .blocks
            .iter()
            .flat_map(|b| &b.insts)
            .filter(|i| matches!(i.op, Op::Store(_)))
            .count(),
        1
    );
    let d = Device::new(Target::G13Simulator);
    let e = d.compile(&fused, Default::default()).expect("compile");
    let x = d.buffer_from(&[1_f32, 2., 3., 4.]);
    let mut y = d.buffer_from(&[1_f32; 4]);
    e.launch(
        launch_1d(1, 4),
        &mut [
            Argument::scalar(3_i32),
            Argument::scalar(2_f32),
            x.input(),
            y.inout(),
        ],
    )
    .expect("launch");
    assert_eq!(y.read(), [5., 9., 13., 1.]);
}

#[test]
fn tiers_preserve_guarded_outputs_and_separate_cache_entries() {
    use kir_runtime::{NumericalOptions, OptimizationTier};
    let d = Device::new(Target::G13Simulator);
    let program = saxpy(false);
    let default = d.compile(&program, Default::default()).expect("default");
    for tier in [
        OptimizationTier::O1,
        OptimizationTier::O2,
        OptimizationTier::O3,
    ] {
        let exe = d
            .compile_with_tier(&program, tier, Default::default())
            .expect("compile");
        let hit = d
            .compile_with_tier(&program, tier, Default::default())
            .expect("cache hit");
        assert!(hit.shares_code_with(&exe));
        assert_eq!(exe.shares_code_with(&default), tier == OptimizationTier::O2);
        let b = exe.binary().expect("G13");
        assert_eq!(
            b.tier1.opt_report.search.is_some(),
            tier == OptimizationTier::O3
        );
        if tier == OptimizationTier::O3 {
            assert_eq!(b.silicon, default.binary().expect("O2").silicon);
            assert_eq!(
                b.tier1.opt_report.search.expect("stats").selected,
                agx_codegen::SchedulePolicy::CriticalPath
            );
        }
        let contracted = d
            .compile_with_tier(&program, tier, NumericalOptions { contract: true })
            .expect("contract");
        assert!(!contracted.shares_code_with(&exe));
        let x = d.buffer_from(&[2_f32; 16]);
        let mut y = d.buffer_from(&[1_f32; 16]);
        exe.launch(
            launch_1d(2, 8),
            &mut [
                Argument::scalar(12_i32),
                Argument::scalar(3_f32),
                x.input(),
                y.inout(),
            ],
        )
        .expect("verified tier");
        assert_eq!(y.read()[..12], [7.; 12]);
        assert_eq!(y.read()[12..], [1.; 4]);
    }
    assert_eq!(d.cached_kernels(), 6);
    assert!(matches!(
        Device::new(Target::Cpu(FloatMode::G13)).compile_with_tier(
            &program,
            OptimizationTier::O3,
            Default::default()
        ),
        Err(Error::Unsupported(_))
    ));
}
