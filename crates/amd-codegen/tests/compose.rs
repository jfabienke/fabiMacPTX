// SPDX-License-Identifier: MIT OR Apache-2.0
use amd_codegen::compose::{Candidates, Inputs};
use amd_isa::AmdTarget;
use kir::interp::{Launch, pack_params, run};
type Test = Result<(), Box<dyn std::error::Error>>;

const ADD: &str = r#".version 8.0
.target sm_80
.address_size 64
.visible .entry arbitrary(.param .u64 a,.param .u64 b,.param .u64 c,.param .u32 n){
.reg .b32 %r<6>;
.reg .b64 %rd<9>;
.reg .pred %p;
.reg .f32 %f<4>;
ld.param.u64 %rd1,[a];
ld.param.u64 %rd2,[b];
ld.param.u64 %rd3,[c];
ld.param.u32 %r1,[n];
mov.u32 %r2,%tid.x;
mov.u32 %r3,%ntid.x;
mov.u32 %r4,%ctaid.x;
mad.lo.s32 %r5,%r3,%r4,%r2;
setp.ge.s32 %p,%r5,%r1;
@%p bra DONE;
mul.wide.s32 %rd4,%r5,4;
add.s64 %rd5,%rd1,%rd4;
add.s64 %rd6,%rd2,%rd4;
add.s64 %rd7,%rd3,%rd4;
ld.global.f32 %f1,[%rd5];
ld.global.f32 %f2,[%rd6];
add.f32 %f3,%f1,%f2;
st.global.f32 [%rd7],%f3;
DONE:
ret;
}"#;

#[test]
fn guarded_map_reuses_binaries_and_preserves_every_byte() -> Test {
    let m = kir::ptx::lower(ADD)?;
    let k = &m.kernels[0];
    let block = [256, 1, 1];
    let p = Candidates::build(k, AmdTarget::mi350x(), block, false)?;
    assert_eq!(p.artifacts().len(), 2, "{:?}", p.analysis());
    assert!(
        Candidates::build(k, AmdTarget::mi300x(), block, false)?
            .artifacts()
            .is_empty()
    );
    for (n, groups, gap) in [(260, 2, 16), (260, 1, 32), (4, 2, 0), (512, 2, 48)] {
        let launch = Launch {
            block,
            grid: [groups, 1, 1],
            ..Launch::default()
        };
        let size = n * 4;
        let mut bytes = vec![0xab; gap];
        let mut ranges = vec![];
        for x in [2.0f32, 3.0, 99.0] {
            ranges.push((bytes.len(), size));
            bytes.extend(x.to_le_bytes().repeat(n));
        }
        let params = pack_params(
            k,
            &[
                gap as u64,
                (gap + size) as u64,
                (gap + size * 2) as u64,
                n as u64,
            ],
        )?;
        let input = Inputs {
            launch,
            params: &params,
            ranges: &ranges,
            arena: &bytes,
        };
        let mut expected = bytes.clone();
        run(k, launch, &params, &mut expected, &[])?;
        for j in 0..2 {
            assert_eq!(p.simulate(j, &input)?, expected);
        }
        for rem in 1..4 {
            let tail = pack_params(
                k,
                &[
                    gap as u64,
                    (gap + size) as u64,
                    (gap + size * 2) as u64,
                    (n - rem) as u64,
                ],
            )?;
            let mut reference = bytes.clone();
            run(k, launch, &tail, &mut reference, &[])?;
            for j in 0..2 {
                assert_eq!(
                    p.simulate(
                        j,
                        &Inputs {
                            params: &tail,
                            ..input
                        }
                    )?,
                    reference
                );
            }
        }
        for (off, count, reason) in [
            (gap + 4, 4, "alignment"),
            (gap + size * 2, 4, "alias"),
            (gap, 0, "empty_domain"),
        ] {
            let bad = pack_params(
                k,
                &[
                    off as u64,
                    (gap + size) as u64,
                    (gap + size * 2) as u64,
                    count,
                ],
            )?;
            let result = p.eligible(&Inputs {
                params: &bad,
                ..input
            });
            assert_eq!(result, Err(reason));
        }
        assert_eq!(
            p.eligible(&Inputs {
                ranges: &ranges[..2],
                ..input
            }),
            Err("span")
        );
    }
    for source in [
        ADD.replace("add.f32", "add.ftz.f32"),
        ADD.replace("ge.s32", "ge.u32"),
        ADD.replace("ld.global.f32", "ld.volatile.global.f32"),
    ] {
        let m = kir::ptx::lower(source.as_str())?;
        assert!(
            Candidates::build(&m.kernels[0], AmdTarget::mi350x(), block, false)?
                .artifacts()
                .is_empty()
        );
    }
    Ok(())
}

#[test]
fn guarded_map_handles_exceptional_operands() -> Test {
    let m = kir::ptx::lower(ADD)?;
    let k = &m.kernels[0];
    let launch = Launch {
        block: [256, 1, 1],
        grid: [1; 3],
        ..Launch::default()
    };
    let p = Candidates::build(k, AmdTarget::mi350x(), launch.block, false)?;
    let params = pack_params(k, &[0, 32, 64, 8])?;
    let x = [
        f32::INFINITY,
        f32::NEG_INFINITY,
        -0.0,
        0.0,
        f32::from_bits(1),
        f32::NAN,
        f32::MAX,
        -1.0,
    ];
    let mut bytes = x
        .iter()
        .flat_map(|x| x.to_le_bytes())
        .collect::<Vec<_>>()
        .repeat(2);
    bytes.resize(96, 0xab);
    let mut expected = bytes.clone();
    run(k, launch, &params, &mut expected, &[])?;
    for j in 0..2 {
        let got = p.simulate(
            j,
            &Inputs {
                launch,
                params: &params,
                ranges: &[(0, 32), (32, 32), (64, 32)],
                arena: &bytes,
            },
        )?;
        assert_eq!(&got[64..], &expected[64..]);
    }
    Ok(())
}

#[test]
fn profiles_freeze_training_choice_and_reject_stale_evidence() -> Test {
    use amd_codegen::compose::{Profiles, Sweep, Workload};
    let workload = Workload {
        device_stack: "gfx950/hip-test".into(),
        objective: "resident".into(),
        domain: "test".into(),
        objects: vec![vec![vec![1]], vec![vec![2]], vec![vec![3]]],
    };
    let train = Sweep {
        workload: workload.clone(),
        run_id: "1".into(),
        input_id: "1".into(),
        medians: vec![[103; 2], [100; 2], [101; 2]],
        outputs_ok: true,
        guards_ok: true,
        inputs_ok: true,
    };
    let hold = Sweep {
        run_id: "2".into(),
        input_id: "2".into(),
        ..train.clone()
    };
    let mut cache = Profiles::default();
    assert_eq!(cache.record(train.clone(), hold.clone())?, 1);
    assert_eq!(cache.lookup(&workload), 1);
    let mut wrong = workload.clone();
    wrong.device_stack.push('x');
    assert_eq!(cache.lookup(&wrong), 0);
    wrong = workload.clone();
    wrong.objects[0][0][0] = 42;
    assert_eq!(cache.lookup(&wrong), 0);
    assert!(cache.record(train.clone(), hold.clone()).is_err());
    assert_eq!(cache.lookup(&workload), 0);
    let mut weaker = hold.clone();
    weaker.medians[1][1] = 101;
    weaker.medians[2] = [1; 2];
    assert_eq!(Profiles::default().record(train.clone(), weaker)?, 0);
    for invalid in [
        train.clone(),
        Sweep {
            guards_ok: false,
            ..hold.clone()
        },
        Sweep {
            workload: wrong,
            ..hold.clone()
        },
        Sweep {
            medians: vec![],
            ..hold
        },
    ] {
        assert!(Profiles::default().record(train.clone(), invalid).is_err());
    }
    Ok(())
}

#[test]
fn measured_dispatch_rechecks_grid_and_offsets() -> Test {
    use amd_codegen::compose::{Package, Profiles, Route, Sweep};
    let m = kir::ptx::lower(ADD)?;
    let k = &m.kernels[0];
    let launch = Launch {
        block: [256, 1, 1],
        grid: [2, 1, 1],
        ..Launch::default()
    };
    let arena = vec![0; 3 * 1040];
    let params = pack_params(k, &[0, 1040, 2080, 259])?;
    for route in [Route::General, Route::Reusable] {
        let p = Package::compile(k, AmdTarget::mi350x(), launch.block, route)?;
        let input = || Inputs {
            launch,
            params: &params,
            ranges: &[(0, 1040), (1040, 1040), (2080, 1040)],
            arena: &arena,
        };
        let key = p.workload(&input(), "mock-device")?;
        let run = |id: &str| Sweep {
            workload: key.clone(),
            run_id: id.into(),
            input_id: id.into(),
            medians: vec![[220; 2], [210; 2], [180; 2]],
            outputs_ok: true,
            guards_ok: true,
            inputs_ok: true,
        };
        let mut profiles = Profiles::default();
        profiles.record(run("t"), run("c"))?;
        let dispatch = p.bind(input(), "mock-device", &profiles)?;
        assert_eq!(dispatch.artifact().report().schedule, "map_packed");
        let budget = amd_codegen::compose::Budget {
            extra_setup_ns: 81,
            expected_launches: 2,
        };
        let cold = p.bind_with_budget(input(), "mock-device", &profiles, Some(budget))?;
        assert_eq!(cold.decision().break_even_launches, Some(3));
        assert_eq!(cold.artifact(), p.control());
        let warm = p.bind_with_budget(
            input(),
            "mock-device",
            &profiles,
            Some(amd_codegen::compose::Budget {
                expected_launches: 3,
                ..budget
            }),
        )?;
        assert_eq!(warm.artifact(), dispatch.artifact());
        let prepared = p.prepare(&input(), "mock-device", &profiles, None)?;
        assert_eq!(
            prepared.bind(input(), "mock-device")?.artifact(),
            dispatch.artifact()
        );
        assert_eq!(
            prepared.bind(input(), "new-driver")?.artifact(),
            p.control()
        );
        let shorter = pack_params(k, &[0, 1040, 2080, 258])?;
        assert_eq!(
            prepared
                .bind(
                    Inputs {
                        params: &shorter,
                        ..input()
                    },
                    "mock-device"
                )?
                .artifact(),
            p.control()
        );
        let changed = vec![0x01; arena.len()];
        let again = prepared.bind(
            Inputs {
                arena: &changed,
                ..input()
            },
            "mock-device",
        )?;
        assert_eq!(again.artifact(), dispatch.artifact());
        assert_eq!(
            again.simulate()?,
            p.bind(
                Inputs {
                    arena: &changed,
                    ..input()
                },
                "other",
                &profiles
            )?
            .simulate()?
        );
        assert!(
            prepared
                .bind(
                    Inputs {
                        launch: Launch {
                            grid: [0, 1, 1],
                            ..launch
                        },
                        ..input()
                    },
                    "mock-device"
                )
                .is_err()
        );
        let modified = prepared.bind(
            Inputs {
                ranges: &[(0, 1040), (1040, 1040), (2080, 1036)],
                ..input()
            },
            "mock-device",
        )?;
        assert_eq!(modified.artifact(), p.control());
        assert_eq!(
            dispatch.simulate()?,
            p.bind(input(), "different", &profiles)?.simulate()?
        );
        assert!(
            p.bind(
                Inputs {
                    launch: Launch {
                        grid: [2, 2, 1],
                        ..launch
                    },
                    ..input()
                },
                "mock-device",
                &profiles
            )
            .is_err()
        );
        assert!(
            p.bind(
                Inputs {
                    ranges: &[(0, 1041), (1040, 1040), (2080, 1040)],
                    ..input()
                },
                "mock-device",
                &profiles
            )
            .is_err()
        );
        let other = pack_params(k, &[4, 1040, 2080, 259])?;
        let shifted = p.bind(
            Inputs {
                params: &other,
                ..input()
            },
            "mock-device",
            &profiles,
        );
        if route == Route::General {
            assert!(shifted.is_err());
        } else {
            assert_eq!(shifted?.artifact(), p.control());
        }
        let shorter = Launch {
            grid: [1; 3],
            ..launch
        };
        assert_eq!(
            p.bind(
                Inputs {
                    launch: shorter,
                    ..input()
                },
                "mock-device",
                &profiles
            )?
            .artifact(),
            p.control()
        );
    }
    Ok(())
}

#[test]
fn graph_cuts_observable_edges_and_preserves_rounded_stages() -> Test {
    use amd_codegen::compose::{Graph, Profiles};
    let mut b = kir::builder::KernelBuilder::new("ax");
    let x = b.input::<f32>("x");
    let y = b.inout::<f32>("y");
    let i = b.global_id_x_i32();
    let a = b.load(x, i);
    let t = b.load(y, i);
    let product = b.mul(a, t);
    let sum = b.add(product, a);
    b.store(y, i, sum);
    let k = b.finish()?;
    let x = (0..512).map(|j| j as f32 / 255.0).collect::<Vec<_>>();
    let y = vec![0.7; 512];
    for edges in [[false, false, false], [false, true, false], [true; 3]] {
        let graph = Graph::compile(&[&k; 4], &edges, AmdTarget::mi350x(), 128)?;
        let refs = graph.simulate(0, &x, &y)?;
        for j in 1..=2 {
            assert_eq!(
                graph.chains()[j].len(),
                1 + edges.iter().filter(|b| **b).count()
            );
            assert_eq!(graph.simulate(j, &x, &y)?, refs);
        }
        assert_eq!(graph.select(512, 4, "test", &Profiles::default())?.len(), 4);
    }
    Ok(())
}

#[test]
fn guarded_saxpy_keeps_inactive_suffix_and_runtime_alpha() -> Test {
    let m: kir::ir::Module = include_str!("../../../examples/kir/saxpy.kir").parse()?;
    let k = &m.kernels[0];
    let launch = Launch {
        block: [256, 1, 1],
        grid: [2, 1, 1],
        ..Launch::default()
    };
    let p = Candidates::build(k, AmdTarget::mi350x(), launch.block, false)?;
    for (n, alpha) in [(1, 0.25f32), (259, -2.5), (260, 0.375), (512, -0.5)] {
        let arena = (0..1024)
            .flat_map(|i| ((i % 13) as f32 / 7.0).to_le_bytes())
            .collect::<Vec<_>>();
        let params = pack_params(k, &[n, alpha.to_bits().into(), 0, 2048])?;
        let mut reference = arena.clone();
        run(k, launch, &params, &mut reference, &[])?;
        for j in 0..2 {
            let got = p.simulate(
                j,
                &Inputs {
                    launch,
                    params: &params,
                    ranges: &[(0, 2048), (2048, 2048)],
                    arena: &arena,
                },
            )?;
            assert_eq!(got, reference);
        }
    }
    Ok(())
}

#[test]
fn full_mask_broadcast_reductions_only() -> Test {
    use kir::builder::{SubgroupSum, SubgroupWidth};
    let launch = Launch {
        block: [128, 1, 1],
        grid: [1; 3],
        ..Launch::default()
    };
    for width in [SubgroupWidth::Logical32, SubgroupWidth::Native] {
        let k = SubgroupSum::plan(width, 64, 128)?.expand()?;
        let p = Candidates::build(k.kernel(), AmdTarget::mi350x(), launch.block, false)?;
        assert_eq!(p.artifacts().len(), 2);
        let params = pack_params(k.kernel(), &[0, 512])?;
        let mut bytes = vec![0; 1024];
        for (i, n) in [(0, 1u32), (31, u32::MAX), (32, 7), (63, 100)] {
            bytes[i * 4..i * 4 + 4].copy_from_slice(&n.to_le_bytes());
        }
        let mut expected = bytes.clone();
        run(k.kernel(), launch, &params, &mut expected, &[])?;
        for j in 0..2 {
            assert_eq!(
                p.simulate(
                    j,
                    &Inputs {
                        launch,
                        params: &params,
                        ranges: &[(0, 512), (512, 512)],
                        arena: &bytes
                    }
                )?,
                expected
            );
        }
        let mut partial = k.kernel().clone();
        for i in &mut partial.blocks[0].insts {
            if i.op == kir::ir::Op::Const(u32::MAX as u64) {
                i.op = kir::ir::Op::Const(1);
            }
        }
        assert!(
            Candidates::build(&partial, AmdTarget::mi350x(), launch.block, false)?
                .artifacts()
                .is_empty()
        );
        assert!(
            Candidates::build(k.kernel(), AmdTarget::mi350x(), [96, 1, 1], false)?
                .artifacts()
                .is_empty()
        );
    }
    Ok(())
}

#[test]
fn k32_products_preserve_layout_and_precision() -> Test {
    use amd_codegen::compose::{Layout, Matrices, Profiles};
    use kir::builder::{MatrixInput, MatrixPlan};
    for (input, one) in [(MatrixInput::F16, 0x3c00), (MatrixInput::Bf16, 0x3f80)] {
        let plan = MatrixPlan { n: 128, input };
        let row = Matrices::compile(plan, Layout::RowMajor, AmdTarget::mi350x())?;
        let k8 = Matrices::compile(plan, Layout::K8, AmdTarget::mi350x())?;
        let a = (0..128 * 128)
            .map(|j| if j % 129 == 0 { one } else { 0 })
            .collect::<Vec<_>>();
        let b = (0..128 * 128)
            .map(|j| if j % 7 == 0 { one } else { 0 })
            .collect::<Vec<_>>();
        let expected = b
            .iter()
            .flat_map(|&v| if v == one { 1f32 } else { 0f32 }.to_le_bytes())
            .collect::<Vec<_>>();
        let packed = k8.pack(&a, &b)?;
        assert!(row.simulate(0, &packed).is_err());
        for graph in [row, k8] {
            let data = graph.pack(&a, &b)?;
            let empty = Profiles::default();
            assert!(
                graph
                    .select(&data, 8, expected.len(), "test", &empty)
                    .is_err()
            );
            assert!(
                graph
                    .select(&data, 16, expected.len() - 4, "test", &empty)
                    .is_err()
            );
            let (_, grid) = graph.select(&data, 16, expected.len(), "test", &empty)?;
            assert_eq!(grid, 4);
            for j in 0..3 {
                assert!(graph.simulate(j, &data)? == expected);
            }
        }
        assert!(Matrices::compile(plan, Layout::K8, AmdTarget::mi300x()).is_err());
    }
    Ok(())
}

#[test]
fn cache_distinguishes_abi_and_source_and_evicts() -> Test {
    use amd_codegen::compose::{PackageCache, Route};
    use std::sync::Arc;
    let m = kir::ptx::lower(ADD)?;
    let k = &m.kernels[0];
    let mut cache = PackageCache::new(1);
    let load = |cache: &mut PackageCache, k: &kir::ir::Kernel, route| {
        cache.compile(k, AmdTarget::mi350x(), [256, 1, 1], route)
    };
    let a = load(&mut cache, k, Route::General)?;
    assert!(Arc::ptr_eq(&a, &load(&mut cache, k, Route::General)?));
    let b = load(&mut cache, k, Route::Reusable)?;
    assert!(!Arc::ptr_eq(&a, &b));
    assert!(!Arc::ptr_eq(&a, &load(&mut cache, k, Route::General)?));
    let mut renamed = k.clone();
    renamed.name = "renamed".into();
    let c = load(&mut cache, &renamed, Route::General)?;
    assert!(!Arc::ptr_eq(&c, &load(&mut cache, k, Route::General)?));
    Ok(())
}

#[test]
#[cfg(not(feature = "scalarize"))]
fn dispatch_uniforms_recheck_shared_storage_and_profile_identity() -> Test {
    use amd_codegen::compose::{Package, Route};
    let module: kir::ir::Module =
        include_str!("../../../examples/kir/shared_reverse.kir").parse()?;
    let k = &module.kernels[0];
    let pkg = Package::compile(k, AmdTarget::mi350x(), [8, 1, 1], Route::Reusable)?;
    let choices = pkg.candidates();
    assert_eq!(choices.artifacts().len(), 1);
    let alternative = &choices.artifacts()[0];
    assert_eq!(alternative.contract(), pkg.control().contract());
    assert!(alternative.report().inst_count < pkg.control().report().inst_count);
    let params = pack_params(k, &[0, 32])?;
    let mut arena = (0_u32..8).flat_map(u32::to_le_bytes).collect::<Vec<_>>();
    arena.resize(64, 0xa5);
    let mut expected = arena.clone();
    expected[32..].copy_from_slice(
        &(0_u32..8)
            .rev()
            .flat_map(u32::to_le_bytes)
            .collect::<Vec<_>>(),
    );
    let mut keys = Vec::new();
    for dynamic_shared in [0, 64, 65504, 65505, usize::MAX] {
        let input = Inputs {
            launch: Launch {
                block: [8, 1, 1],
                dynamic_shared,
                ..Launch::default()
            },
            arena: &arena,
            params: &params,
            ranges: &[(0, 32), (32, 32)],
        };
        if dynamic_shared > 65504 {
            assert_eq!(choices.eligible(&input), Err("contract"));
            assert!(choices.simulate(0, &input).is_err());
            assert!(pkg.workload(&input, "test").is_err());
        } else {
            keys.push(pkg.workload(&input, "test")?.domain);
            assert_eq!(choices.simulate(0, &input)?, expected);
        }
    }
    keys.sort();
    keys.dedup();
    assert_eq!(keys.len(), 3);
    Ok(())
}

#[test]
fn aligned_span_checks_match_widened_arithmetic() {
    // All supported power-of-two widths, including short tails and offsets
    // whose mathematical end cannot be represented in a 32-bit register.
    for width in [1u32, 2, 4, 8, 16] {
        let edges = (0..=64).chain([
            i32::MAX as u32,
            1 << 31,
            u32::MAX - 16,
            u32::MAX - 8,
            u32::MAX - 7,
            u32::MAX - 3,
            u32::MAX - 1,
            u32::MAX,
        ]);
        for at in edges.clone() {
            for len in edges.clone() {
                let allowed =
                    at.is_multiple_of(width) && u64::from(at) + u64::from(width) <= u64::from(len);
                let mask = width - 1;
                assert_eq!((at & mask) == 0 && (at | mask) < len, allowed);
                let limit = len & width.wrapping_neg();
                for high in [0, 1, 2, 1 << 31, u32::MAX] {
                    let fault = high | (at & mask) | u32::from(at >= limit);
                    assert_eq!(fault == 0, high == 0 && allowed);
                }
            }
        }
    }
}

#[test]
#[cfg(not(feature = "scalarize"))]
fn checked_alternative_preserves_partial_words_misalignment_and_faults() -> Test {
    use amd_codegen::compose::{Package, Route};
    let m: kir::ir::Module =
        include_str!("../../../benchmarks/shared/fixtures/load_store_load.kir").parse()?;
    let k = &m.kernels[0];
    let pkg = Package::compile(k, AmdTarget::mi350x(), [1; 3], Route::Reusable)?;
    let choices = pkg.candidates();
    assert_eq!(choices.artifacts().len(), 1);
    for (x, len, valid) in [
        (12, 16, true),
        (12, 17, true),
        (12, 15, false),
        (13, 20, false),
        (16, 16, false),
        (1 << 32, 16, false),
        (2 << 32, 16, false),
        (1 << 63, 16, false),
        (14, 20, false),
        (u32::MAX as u64 - 3, 16, false),
        (0, 3, false),
    ] {
        let arena = vec![0; len];
        let params = pack_params(k, &[x, 4, 8, 0])?;
        let input = Inputs {
            launch: Launch::default(),
            arena: &arena,
            params: &params,
            ranges: &[(0, len)],
        };
        let variant = choices.simulate(0, &input);
        let control = pkg.bind(input, "offline", &Default::default())?.simulate();
        assert_eq!(variant.is_ok(), valid, "at={x} len={len}: {variant:?}");
        assert_eq!(variant, control);
    }
    Ok(())
}

#[test]
#[cfg(not(feature = "scalarize"))]
fn compact_bounds_keep_volatile_reads_and_ordered_group_ids() -> Test {
    use amd_codegen::compose::{Package, Route};
    let text = include_str!("../../../benchmarks/shared/fixtures/load_store_load.kir");
    for (load, store, ordered) in [
        ("volatile", "volatile", false),
        ("acquire", "release", true),
    ] {
        let module: kir::ir::Module = text
            .replace("special tid.x", "special ctaid.x")
            .replace("load gpu relaxed %18", &format!("load gpu {load} %18"))
            .replace("store gpu relaxed %23", &format!("store gpu {store} %23"))
            .parse()?;
        let k = &module.kernels[0];
        let pkg = Package::compile(k, AmdTarget::mi350x(), [1; 3], Route::Reusable)?;
        let choices = pkg.candidates();
        let other = choices.checked_program().ok_or("missing checked program")?;
        assert_eq!(other.ordered_dispatches(), ordered);
        // Sharing lowering must preserve the independently compiled objects,
        // including the original ordering of loads around an aliased store.
        let (base, paired) =
            Candidates::compile_reusable_comparison(k, AmdTarget::mi350x(), [1; 3])?;
        assert_eq!(base.artifact().hsaco_bytes(), pkg.control().hsaco_bytes());
        assert_eq!(paired.id(0), choices.id(0));
        assert_eq!(
            paired
                .checked_program()
                .ok_or("missing paired program")?
                .artifact()
                .hsaco_bytes(),
            other.artifact().hsaco_bytes()
        );
        assert!(other.artifact().report().inst_count < pkg.control().report().inst_count);
        assert_eq!(
            other.artifact().report().wait_count,
            pkg.control().report().wait_count
        );
        let params = pack_params(k, &[0, 0, 12, 0])?;
        let launch = Launch {
            grid: [3, 1, 1],
            ..Launch::default()
        };
        let arena = [1u32, 2, 3, 0, 0, 0]
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect::<Vec<_>>();
        let mut expected = arena.clone();
        run(k, launch, &params, &mut expected, &[])?;
        assert_eq!(
            expected,
            [7u32, 7, 7, 8, 9, 10]
                .into_iter()
                .flat_map(u32::to_le_bytes)
                .collect::<Vec<_>>()
        );
        let input = Inputs {
            launch,
            arena: &arena,
            params: &params,
            ranges: &[(0, 12), (12, 12)],
        };
        assert_eq!(choices.simulate(0, &input)?, expected);
        assert_eq!(
            pkg.bind(input, "offline", &Default::default())?
                .simulate()?,
            expected
        );
    }
    Ok(())
}

#[test]
#[cfg(not(feature = "scalarize"))]
fn module_alternative_needs_the_full_loader() -> Test {
    let source = include_str!("../../../benchmarks/shared/fixtures/module_bounds.kir");
    let module: kir::ir::Module = source.parse()?;
    let kernel = &module.kernels[0];
    let target = AmdTarget::mi350x();
    let control = amd_codegen::general::compile_reusable(kernel, target, [1; 3])?;
    let candidates = || Candidates::build(kernel, target, [1; 3], false);
    assert!(
        candidates()?
            .with_scalarization(kernel, &control)?
            .artifacts()
            .is_empty()
    );
    let full = candidates()?.with_checked_comparison(kernel, &control)?;
    let params = pack_params(kernel, &[256])?;
    let mut image = vec![0_u8; 260];
    image[..4].copy_from_slice(&91_u32.to_le_bytes());
    let ranges = [(0, 4), (256, 4)];
    let input = Inputs {
        launch: Launch::default(),
        arena: &image,
        params: &params,
        ranges: &ranges,
    };
    assert_eq!(full.eligible(&input), Err("external_bindings"));
    assert!(
        full.workload(control.artifact(), &input, "test", "resident")
            .is_err()
    );
    assert!(full.simulate(0, &input).is_err());
    let other = full.checked_program().ok_or("missing module comparison")?;
    other.simulate(Launch::default(), &params, &mut image, &[], &ranges)?;
    assert_eq!(image[..4], 7_u32.to_le_bytes());
    assert_eq!(image[256..], 91_u32.to_le_bytes());
    assert!(image[4..256].iter().all(|&b| b == 0));
    Ok(())
}

#[test]
fn general_operand_schedule_preserves_guards_and_array_contract() -> Test {
    use amd_codegen::compose::{Package, Route};
    let m = kir::ptx::lower(ADD.replace("add.f32 %f3", "mul.f32 %f3").as_str())?;
    let k = &m.kernels[0];
    for width in [7, 32, 64, 256] {
        let block = [width, 1, 1];
        let old = Package::compile(k, AmdTarget::mi300x(), block, Route::General)?;
        assert!(old.candidates().artifacts().is_empty());
        let pkg = Package::compile(k, AmdTarget::mi350x(), block, Route::General)?;
        let choices = pkg.candidates();
        assert_eq!(choices.id(0), "general_operands");
        let variant = &choices.artifacts()[0];
        assert_eq!(variant.contract(), pkg.control().contract());
        assert!(variant.report().inst_count < pkg.control().report().inst_count);
        assert!(variant.report().vgpr_count <= pkg.control().report().vgpr_count);
        let len = width as usize * 8;
        let ranges = [(0, len), (len, len), (2 * len, len)];
        let mut bytes = vec![0x5a; 3 * len];
        for (i, dst) in bytes[..2 * len]
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .enumerate()
        {
            dst.copy_from_slice(&((i % 31) as f32 - 15.0).to_le_bytes());
        }
        let launch = Launch {
            block,
            grid: [2, 1, 1],
            ..Launch::default()
        };
        for n in [0, 1, width - 1, width, width + 1, width * 2] {
            let params = pack_params(k, &[0, len as u64, (len * 2) as u64, u64::from(n)])?;
            let input = Inputs {
                launch,
                params: &params,
                arena: &bytes,
                ranges: &ranges,
            };
            let mut expected = bytes.clone();
            run(k, launch, &params, &mut expected, &[])?;
            assert_eq!(choices.simulate(0, &input)?, expected);
            for grid in [[0, 1, 1], [1, 2, 1]] {
                assert!(
                    choices
                        .eligible(&Inputs {
                            launch: Launch { grid, ..launch },
                            ..input
                        })
                        .is_err()
                );
            }
            for bad in [0, 4, (len * 2) as u64] {
                let wrong = pack_params(k, &[0, bad, (len * 2) as u64, u64::from(n)])?;
                assert!(
                    choices
                        .eligible(&Inputs {
                            params: &wrong,
                            ..input
                        })
                        .is_err()
                );
            }
        }
    }
    Ok(())
}

#[test]
fn parallel_operands_preserve_independent_warp_votes() -> Test {
    use amd_codegen::compose::{Package, Route};
    for mode in ["any", "all"] {
        let src = format!(
            r#".version 8.0
.target sm_80
.address_size 64
.visible .entry vote_test(.param .u64 x, .param .u64 y) {{
.reg .b64 %rd<6>;
.reg .b32 %r<4>;
.reg .pred %p<3>;
ld.param.u64 %rd1,[x];
ld.param.u64 %rd2,[y];
mov.u32 %r1,%tid.x;
mul.wide.s32 %rd3,%r1,4;
add.s64 %rd4,%rd1,%rd3;
ld.global.u32 %r2,[%rd4];
setp.ne.s32 %p1,%r2,0;
vote.sync.{mode}.pred %p2,%p1,0xffffffff;
selp.u32 %r3,1,0,%p2;
add.s64 %rd5,%rd2,%rd3;
st.global.u32 [%rd5],%r3;
ret;
}}"#
        );
        let module = kir::ptx::lower(src.as_str())?;
        let k = &module.kernels[0];
        let block = [96, 1, 1];
        let launch = Launch {
            block,
            ..Launch::default()
        };
        let p = Package::compile(k, AmdTarget::mi350x(), block, Route::General)?;
        let plan = p.candidates();
        assert_eq!(plan.id(0), "parallel_operands");
        assert_eq!(p.control().contract(), plan.artifacts()[0].contract());
        assert_eq!(plan.artifacts()[0].report().schedule, "parallel");
        let n = 96 * 4;
        let params = pack_params(k, &[0, n as u64])?;
        for impulse in [0, 31, 32, 63, 64, 95] {
            let mut arena = vec![0xa5; 2 * n];
            arena[..n].fill(if mode == "any" { 0 } else { 1 });
            arena[4 * impulse..4 * impulse + 4].fill(if mode == "any" { 1 } else { 0 });
            let input = Inputs {
                launch,
                params: &params,
                arena: &arena,
                ranges: &[(0, n), (n, n)],
            };
            let mut reference = arena.clone();
            run(k, launch, &params, &mut reference, &[])?;
            let got = plan.simulate(0, &input)?;
            assert_eq!(got, reference);
            for (lane, bytes) in got[n..].as_chunks::<4>().0.iter().enumerate() {
                let same = lane / 32 == impulse / 32;
                assert_eq!(
                    u32::from_le_bytes(*bytes),
                    u32::from(same == (mode == "any"))
                );
            }
            assert!(
                plan.eligible(&Inputs {
                    launch: Launch {
                        grid: [2, 1, 1],
                        ..launch
                    },
                    ..input
                })
                .is_err()
            );
        }
    }
    Ok(())
}
