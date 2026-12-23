// SPDX-License-Identifier: MIT OR Apache-2.0
#![cfg(feature = "o3-canonical")]

use agx_codegen::{
    FpPolicy, ScoreboardPolicy, SimMemory, access::prove_xyz_access, simulate_binary,
};
use kir_eval::{ArenaArg, Compiler, Launch, OptLevel};

const KIR: &str = include_str!("../../../benchmarks/cuda/workloads/scaling.kir");
const AIR: &str = include_str!("../../../benchmarks/cuda/workloads/scaling.ll");
const PTX: &str = include_str!("../../../benchmarks/cuda/workloads/scaling.ptx");
const OPT: OptLevel = OptLevel::O3 {
    schedule: None,
    fp_policy: FpPolicy::Strict,
    scoreboard: ScoreboardPolicy::BatchSlotZero,
};
const X: usize = 256;
const Z: usize = X + 8192 + 512;
const SIZE: usize = Z + 32 + 256;
const ARGS: [ArenaArg; 4] = [
    ArenaArg::Offset(X),
    ArenaArg::Offset(X),
    ArenaArg::Offset(Z),
    ArenaArg::Word(256),
];

fn logical() -> Launch {
    Launch {
        grid: [8, 1, 1],
        block: [256, 1, 1],
        ..Default::default()
    }
}

#[test]
fn plans_preserve_the_exact_tree_and_all_guard_bytes() {
    let compiler = Compiler::default();
    let mut initial = vec![0xa5; SIZE];
    for (i, word) in initial[X..X + 8192]
        .as_chunks_mut::<4>()
        .0
        .iter_mut()
        .enumerate()
    {
        let v = match i / 256 {
            0 => [1e30_f32, 1., -1e30, 2.][i % 4],
            1 => {
                if i % 32 == 0 {
                    1e30
                } else if i % 32 == 16 {
                    -1e30
                } else {
                    1.
                }
            }
            2 => -0.,
            3 => f32::from_bits((i % 256) as u32),
            4 => f32::from_bits(0x7fc0_1234),
            5 => {
                if i % 2 == 0 {
                    f32::INFINITY
                } else {
                    f32::NEG_INFINITY
                }
            }
            _ => ((i * 1171) % 431) as f32 * if i % 17 == 0 { 1e-10 } else { -0.25 },
        };
        word.copy_from_slice(&v.to_le_bytes());
    }
    let mut expected = None;
    for src in [KIR, PTX, AIR] {
        let name = if src == KIR { "renamed" } else { "row_sum" };
        let module = compiler
            .parse(&src.replace("row_sum", name))
            .expect("fixture");
        let plan = compiler
            .plan_arena(&module, name, logical(), SIZE, &ARGS, OPT)
            .expect("plan");
        assert_eq!(plan.launch.grid, [1, 1, 1], "{}", &src[..20]);
        assert_eq!(plan.launch.block, [256, 1, 1]);
        assert_eq!(plan.metrics.shared_bytes, 0);
        let b = prove_xyz_access(
            &plan.metrics.tier1_binary,
            &plan.metrics.silicon,
            &plan.bindings.0,
            1,
            256,
        )
        .expect("bounds");
        assert_eq!([b.read_x, b.read_y, b.write_z], [8192, 0, 32]);
        assert!(!b.fits([8191, 0, 32]));
        assert!(!b.fits([8192, 0, 31]));
        let original = compiler
            .evaluate_arena(&module, name, logical(), initial.clone(), &ARGS, OPT)
            .expect("original");
        assert_ne!(original.metrics.silicon.code, plan.metrics.silicon.code);
        let uniforms = plan
            .bindings
            .0
            .as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(u32::from_le_bytes)
            .collect();
        let mut mem = SimMemory {
            base_va: 0,
            device: initial.clone(),
            uniforms,
            shared_bytes: 0,
        };
        simulate_binary(
            &plan.metrics.tier1_binary,
            plan.launch.grid,
            plan.launch.block,
            &mut mem,
            10000,
        )
        .expect("simulate");
        assert_eq!(mem.device, original.cpu.output);
        assert_eq!(
            expected.get_or_insert_with(|| plan.metrics.silicon.code.clone()),
            &plan.metrics.silicon.code
        );
    }
}

#[test]
fn different_tree_or_geometry_does_not_regroup() {
    let c = Compiler::default();
    let source = KIR;
    let fallback = |src: &str, l: Launch, args: &[ArenaArg], len| {
        let m = c.parse(src).expect("module");
        let p = c
            .plan_arena(&m, "row_sum", l, len, args, OPT)
            .expect("fallback");
        assert_eq!(p.launch, l);
        let original = c
            .compile_arena(&m, "row_sum", l, len, args, OPT)
            .expect("fixed");
        assert_eq!(p.metrics.silicon, original.0.silicon);
    };
    for (a, b) in [
        ("%34:i32 = const 0x10", "%34:i32 = const 0x8"),
        ("store gpu relaxed %102 %95", "store gpu relaxed %102 %89"),
        ("bitcast %75", "bitcast %62"),
        ("const 0x7\n", "const 0x3\n"),
    ] {
        let changed = source.replacen(a, b, 1);
        assert_ne!(changed, source);
        fallback(&changed, logical(), &ARGS, SIZE);
    }
    let m = c.parse(source).expect("parse");
    assert_eq!(
        c.plan_arena(&m, "row_sum", logical(), SIZE, &ARGS, OPT)
            .expect("match")
            .launch
            .grid,
        [1; 3]
    );
    for rows in [7, 9] {
        fallback(
            source,
            Launch {
                grid: [rows, 1, 1],
                ..logical()
            },
            &ARGS,
            SIZE,
        );
    }
    for (i, v) in [(2, ArenaArg::Offset(X + 4)), (3, ArenaArg::Word(512))] {
        let mut args = ARGS;
        args[i] = v;
        fallback(source, logical(), &args, SIZE);
    }
    fallback(source, logical(), &ARGS, Z + 28);
}
