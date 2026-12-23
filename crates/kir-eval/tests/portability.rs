// SPDX-License-Identifier: MIT OR Apache-2.0
//! Portable fixtures use a fixed oracle independent of the target backend.
use kir_eval::{Compiler, FloatMode, Launch, OptLevel, load_case};

#[test]
fn logical_warps_keep_ballots_broadcasts_and_lane_numbers_separate() {
    let compiler = Compiler::default();
    let module = compiler
        .parse(include_str!("../../../examples/kir/logical_warps.kir"))
        .expect("verified KIR");
    let case = load_case(include_str!(
        "../../../examples/kir/logical_warps.case.json"
    ))
    .expect("two logical warps");

    // Thread 35 votes in lane 3 of the second warp. Each warp also
    // broadcasts the linear thread number of its own lane zero.
    let mut expected = case.initial_memory().to_vec();
    let (offset, len) = case.buffers()["out"];
    assert_eq!(len, 64 * 4);
    for tid in 0..64_u32 {
        let ballot = if tid < 32 { 0 } else { 1_u32 << 3 };
        let word = (ballot << 8) | ((tid / 32 * 32) << 1) | (tid % 32);
        let start = offset as usize + tid as usize * 4;
        expected[start..start + 4].copy_from_slice(&word.to_le_bytes());
    }

    for block in [[64, 1, 1], [16, 4, 1], [8, 8, 1]] {
        let case = case.with_launch(Launch {
            block,
            ..case.launch()
        });
        for mode in [FloatMode::Ptx, FloatMode::G13] {
            let result = compiler
                .evaluate(
                    &module,
                    Some("logical_warps"),
                    &case,
                    mode,
                    OptLevel::O2 { unroll_factor: 4 },
                    None,
                )
                .expect("evaluate logical warp fixture");
            assert!(result.cpu.check.expect("integer oracle").ok);
            assert_eq!(result.cpu.output, expected, "{block:?} {mode:?}");
            assert!(result.simulation.ok, "{block:?} {mode:?}");
        }
    }
}

#[test]
fn row_sum_requirements_survive_all_three_frontends_and_recheck_launches() {
    use kir::ir::{Barrier, Op, Ordering, Scope, Shuffle, Space, Type};
    use kir_eval::capability::TargetEnvironment;

    let g13 = TargetEnvironment::g13();
    for src in [
        include_str!("../../../benchmarks/cuda/workloads/scaling.kir"),
        include_str!("../../../benchmarks/cuda/workloads/scaling.ptx"),
        include_str!("../../../benchmarks/cuda/workloads/scaling.ll"),
    ] {
        let (m, fmt) = kir_eval::parse_module_auto(src).expect("verified scaling module");
        let row = m.kernel("row_sum").expect("selected entry");
        let req = row.requirements(FloatMode::G13).expect("row requirements");
        assert_eq!(req.logical_width(), Some(32), "{fmt}");
        assert_eq!(req.kernel().layout.param, 28);
        assert_eq!(req.kernel().layout.shared, 32);
        assert!(
            req.operations()
                .iter()
                .any(|r| matches!(r.operation.op, Op::Shuffle(Shuffle::Bfly)))
        );
        assert!(req.operations().iter().any(|r| matches!(
            r.operation.op,
            Op::Barrier {
                kind: Barrier::Sync,
                ..
            }
        )));
        assert!(req.operations().iter().any(|r| matches!(r.operation.op, Op::Store(m)
            if r.operation.inputs[0].ty == Type::Ptr(Space::Shared) && m.scope == Scope::Cta && m.order == Ordering::Relaxed)));
        let launch = Launch {
            grid: [7, 1, 1],
            block: [256, 1, 1],
            ..Launch::default()
        };
        let report = g13.assess(&req, Some(launch));
        assert!(report.supported(), "{fmt}: {:?}", report.issues);
        assert_eq!(report.launch, Some(launch));
        let exact = Launch {
            dynamic_shared: g13.max_shared_bytes - 32,
            ..launch
        };
        assert!(g13.assess(&req, Some(exact)).supported());
        for invalid in [
            Launch {
                dynamic_shared: exact.dynamic_shared + 1,
                ..launch
            },
            Launch {
                dynamic_shared: usize::MAX,
                ..launch
            },
            Launch {
                block: [u32::MAX, 2, 1],
                ..launch
            },
            Launch {
                block: [513, 2, 1],
                ..launch
            },
            Launch {
                grid: [1, 0, 1],
                ..launch
            },
        ] {
            assert!(!g13.assess(&req, Some(invalid)).supported());
        }
        for limited in [
            TargetEnvironment {
                max_parameter_bytes: 27,
                ..g13
            },
            TargetEnvironment {
                workgroup_barrier: false,
                ..g13
            },
            TargetEnvironment {
                device_scope: false,
                ..g13
            },
        ] {
            assert!(!limited.assess(&req, Some(launch)).supported());
        }
        assert!(g13.assess(&req, Some(launch)).supported());
    }
}

#[test]
fn different_barrier_sites_across_workgroups_can_pass_a_concrete_launch() {
    // Each CTA takes a different arm. The static check assumes possible
    // divergence, while every lane in each actual warp reaches the same PC.
    let src = r#"
.entry choice() {
    .reg .b32 %r;
    .reg .pred %p;
    mov.u32 %r, %ctaid.x;
    setp.eq.u32 %p, %r, 0;
    @%p bra A;
    bar.warp.sync 3;
    ret;
A:
    bar.warp.sync 3;
    ret;
}
"#;
    let compiler = Compiler::default();
    let module = compiler.parse(src).expect("two barrier sites");
    let case = load_case(r#"{"grid":[2,1,1],"block":[2,1,1],"bufs":{"x":{"u32":[7]}},"check":{"buf":"x","u32":[7]}}"#).expect("two groups");
    let req = module.kernels[0]
        .requirements(FloatMode::G13)
        .expect("verified");
    assert!(req.possible_split_barrier().is_some());
    let result = compiler
        .evaluate(
            &module,
            Some("choice"),
            &case,
            FloatMode::G13,
            OptLevel::O2 { unroll_factor: 4 },
            None,
        )
        .expect("same-site execution");
    assert!(result.simulation.ok);
}
