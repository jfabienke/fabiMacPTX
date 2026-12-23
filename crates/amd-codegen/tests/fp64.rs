// SPDX-License-Identifier: MIT OR Apache-2.0
use amd_codegen::{Fp64Schedule as S, compile_fp64, simulate_fp64, verify_hazards};
use amd_isa::{AmdInst, AmdTarget, Fp64Op, Vgpr, decode_program, encode_program};
use kir::builder::Fp64Plan as P;
use kir::interp::{FloatMode, Launch, run_with_float_mode};

fn compare(p: P, s: S, x: &[f64], y: &[f64], expected: &[f64]) {
    let m = p.expand().expect("KIR expansion");
    let mut global = x
        .iter()
        .chain(y)
        .flat_map(|v| v.to_le_bytes())
        .collect::<Vec<_>>();
    let offset = std::mem::size_of_val(x);
    let params = [0u64.to_le_bytes(), (offset as u64).to_le_bytes()].concat();
    run_with_float_mode(
        &m.kernels[0],
        Launch {
            grid: [y.len() as u32 / 64, 1, 1],
            block: [64, 1, 1],
            dynamic_shared: 0,
            step_limit: 1_000_000,
        },
        &params,
        &mut global,
        &[],
        FloatMode::Ptx,
    )
    .expect("KIR interpreter");
    let reference = expected
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect::<Vec<_>>();
    assert_eq!(&global[offset..], reference);
    for target in [AmdTarget::mi300x(), AmdTarget::mi350x()] {
        let prog = compile_fp64(p, target, 64, s).expect("compile");
        let (got, _) = simulate_fp64(&prog, x, y).expect("simulate");
        assert_eq!(
            got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            expected.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
    }
}

#[test]
fn arithmetic_and_fused_rounding() {
    let mut x = vec![1.0 + f64::EPSILON; 64];
    let mut y = vec![-1.0; 64];
    x[1] = f64::from_bits(1);
    y[1] = 0.0;
    x[2] = -0.0;
    y[2] = -0.0;
    let heat = (0..66)
        .map(|i| f64::from((i * 73) % 17))
        .collect::<Vec<_>>();
    let result = heat
        .windows(3)
        .map(|x| (x[0] + x[2] + 2.0 * x[1]) * 0.25)
        .collect::<Vec<_>>();
    compare(P::Heat1d, S::Pointwise, &heat, &y, &result);
    let alpha = 1.0 - f64::EPSILON;
    for p in [P::Add, P::Multiply, P::Daxpy { alpha }] {
        let expected = x
            .iter()
            .zip(&y)
            .map(|(&a, &b)| match p {
                P::Add => a + b,
                P::Multiply => a * b,
                _ => alpha.mul_add(a, b),
            })
            .collect::<Vec<_>>();
        compare(p, S::Pointwise, &x, &y, &expected);
    }
}

#[test]
fn schedule_preserves_order_and_loop_trip_count() {
    let x = (0..128)
        .map(|i| 1.0 + (i as f64 - 64.0) / 65536.0)
        .collect::<Vec<_>>();
    let expected = x
        .iter()
        .map(|&v| {
            (1..=4)
                .map(|j| (0..16).fold(f64::from(j), |a, _| a.mul_add(v, v)))
                .sum()
        })
        .collect::<Vec<f64>>();
    for (unroll, interleave) in [(1, false), (4, false), (4, true), (16, true)] {
        compare(
            P::FmaChains {
                chains: 4,
                steps: 16,
            },
            S::Chains { unroll, interleave },
            &x,
            &[0.0; 128],
            &expected,
        );
    }
}

#[test]
fn square_matrix_layout_and_prefetch() {
    let n = 16usize;
    let data = (0..2 * n * n)
        .map(|i| ((i * 97) % 43) as f64 - 15.0)
        .collect::<Vec<_>>();
    let c = (0..n * n)
        .map(|i| {
            (0..n).fold(0.0, |v, k| {
                data[k * n + i / n].mul_add(data[n * n + k * n + i % n], v)
            })
        })
        .collect::<Vec<_>>();
    for (tile, pipeline) in [(1, false), (2, false), (2, true)] {
        compare(
            P::Dgemm { n: n as u32 },
            S::Matrix { tile, pipeline },
            &data,
            &vec![0.0; n * n],
            &c,
        );
    }
    let n = 64usize;
    let data = (0..2 * n * n)
        .map(|i| ((i * 71) % 113) as f64 - 49.0)
        .collect::<Vec<_>>();
    let c = (0..n * n)
        .map(|i| {
            (0..n).fold(0.0, |v, k| {
                data[k * n + i / n].mul_add(data[n * n + k * n + i % n], v)
            })
        })
        .collect::<Vec<_>>();
    for tile in [4, 8] {
        let p = compile_fp64(
            P::Dgemm { n: n as u32 },
            AmdTarget::mi350x(),
            64,
            S::Matrix {
                tile,
                pipeline: true,
            },
        )
        .expect("tiling");
        assert_eq!(
            simulate_fp64(&p, &data, &vec![0.0; n * n])
                .expect("matrix")
                .0,
            c
        );
        assert!(p.grid(data.len() - 1, n * n).is_err());
    }
}

#[test]
fn reject_invalid_operands_schedules_and_control_flow() {
    let t = AmdTarget::mi350x();
    let plan = P::FmaChains {
        chains: 4,
        steps: 32,
    };
    let sched = S::Chains {
        unroll: 4,
        interleave: true,
    };
    assert!(compile_fp64(plan, t, 64, S::Pointwise).is_err());
    assert!(compile_fp64(plan, AmdTarget::rx9070xt_wave64(), 64, sched).is_err());
    assert!(
        compile_fp64(
            P::Dgemm { n: 48 },
            t,
            64,
            S::Matrix {
                tile: 4,
                pipeline: true
            }
        )
        .is_err()
    );
    let p = compile_fp64(plan, t, 64, sched).expect("compile");
    assert!(p.grid(63, 63).is_err());
    let a = p.artifact();
    let info = a.hsaco_info();
    let mut insts = decode_program(
        t.arch(),
        &a.hsaco_bytes()[info.code_file_offset..info.code_file_offset + info.code_bytes],
    )
    .expect("decode");
    let branch = insts
        .iter()
        .position(|i| matches!(i, AmdInst::SBranchScc1(_)))
        .expect("branch");
    for d in [0, -1, -3, i16::MIN, 1] {
        insts[branch] = AmdInst::SBranchScc1(d);
        assert!(verify_hazards(t, &a.contract().abi, &insts).is_err());
    }
    let bad = AmdInst::VF64 {
        op: Fp64Op::Fma(Vgpr(255)),
        dst: Vgpr(2),
        a: Vgpr(4),
        b: Vgpr(6),
    };
    assert!(encode_program(t.arch(), &[bad]).is_err());
    let valid = AmdInst::VF64 {
        op: Fp64Op::Add,
        dst: Vgpr(2),
        a: Vgpr(4),
        b: Vgpr(6),
    };
    let mut bytes = encode_program(t.arch(), &[valid]).expect("add");
    assert_eq!(bytes, [2, 0, 0x80, 0xd2, 4, 0x0d, 2, 0]);
    bytes[0] = 3;
    assert!(decode_program(t.arch(), &bytes).is_err());
}

#[test]
fn countdown_requires_drained_memory_even_on_last_iteration() {
    use amd_codegen::{SimError, SimMemory, execute_decoded};
    use amd_isa::{ScalarSrc, Sgpr, SgprPair};
    let target = AmdTarget::mi350x();
    let program = compile_fp64(P::Add, target, 64, S::Pointwise).expect("add");
    let a = program.artifact();
    let code = [
        AmdInst::SMovB32 {
            dst: Sgpr(9),
            src: ScalarSrc::InlineInt(0),
        },
        AmdInst::GlobalLoadU32x2 {
            dst: Vgpr(2),
            vaddr: Vgpr(0),
            saddr: SgprPair(0),
            offset: 0,
        },
        AmdInst::SAddU32 {
            dst: Sgpr(9),
            lhs: ScalarSrc::Sgpr(Sgpr(9)),
            rhs: ScalarSrc::InlineInt(-1),
        },
        AmdInst::SBranchScc1(-4),
        AmdInst::SEndpgm,
    ];
    let mut code = code.to_vec();
    code.insert(
        0,
        AmdInst::VMovB32 {
            dst: Vgpr(0),
            src: amd_isa::VecSrc::from_u32(0),
        },
    );
    assert!(verify_hazards(target, &a.contract().abi, &code).is_err());
    let mut memory = SimMemory::new();
    let va = memory.alloc("kernarg", &[0; 16], false);
    assert!(matches!(
        execute_decoded(
            target,
            &a.hsaco_info().descriptor,
            &code,
            1,
            64,
            va,
            &mut memory
        ),
        Err(SimError::UnwaitedHazard {
            kind: "control_flow",
            ..
        })
    ));
}
