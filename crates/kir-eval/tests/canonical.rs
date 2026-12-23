// SPDX-License-Identifier: MIT OR Apache-2.0
#![cfg(feature = "o3-canonical")]

use agx_codegen::{AgxInst, FpPolicy, ScoreboardPolicy, decode_program};
use kir_eval::{ArenaArg, Compiler, FloatMode, Launch, OptLevel, load_case};

const OPT: OptLevel = OptLevel::O3 {
    schedule: None,
    fp_policy: FpPolicy::Strict,
    scoreboard: ScoreboardPolicy::BatchSlotZero,
};
const AIR: &str = include_str!("../../../benchmarks/cuda/workloads/scaling.ll");
const KIR: &str = include_str!("../../../benchmarks/cuda/workloads/scaling.kir");
// Reversed MAD factors, explicit register block arguments, and y loaded before x.
const PTX: &str = r#"
.entry VecAdd_kernel(.param .u64 x, .param .u64 y, .param .u64 z, .param .u32 n) {
 .reg .b64 %d<11>;
 .reg .b32 %r<6>;
 .reg .pred %p;
 .reg .f32 %f<4>;
 ld.param.u64 %d1,[x];
 ld.param.u64 %d2,[y];
 ld.param.u64 %d3,[z];
 ld.param.u32 %r2,[n];
 mov.u32 %r3,%ntid.x;
 mov.u32 %r4,%ctaid.x;
 mov.u32 %r5,%tid.x;
 mad.lo.s32 %r1,%r3,%r4,%r5;
 setp.ge.s32 %p,%r1,%r2;
 @%p bra done;
 cvta.to.global.u64 %d4,%d1;
 mul.wide.s32 %d5,%r1,4;
 add.s64 %d6,%d4,%d5;
 cvta.to.global.u64 %d7,%d2;
 add.s64 %d8,%d7,%d5;
 ld.global.f32 %f1,[%d8];
 ld.global.f32 %f2,[%d6];
 add.f32 %f3,%f2,%f1;
 cvta.to.global.u64 %d9,%d3;
 add.s64 %d10,%d9,%d5;
 st.global.f32 [%d10],%f3;
done:
 ret;
}"#;

fn case(n: u32, groups: u32) -> kir_eval::CaseSpec {
    load_case(&format!(
        r#"{{
        "grid":[{groups},1,1],"block":[32,1,1],"buffer_guards":true,
        "bufs":{{"x":{{"f32_fill":[2,64]}},"y":{{"f32_fill":[3,64]}},"z":{{"f32_fill":[-7,64]}}}},
        "params":[{{"buf":"x"}},{{"buf":"y"}},{{"buf":"z"}},{{"u32":{n}}}]
    }}"#
    ))
    .expect("fixture")
}

#[test]
fn same_shader_for_partial_and_complete_dispatches_across_frontends() {
    let compiler = Compiler::default();
    let less = KIR
        .replacen("cmp ge true false", "cmp lt true false", 1)
        .replacen("cond %16 ^2 | ^1", "cond %16 ^1 | ^2", 1);
    let at_most = KIR.replacen("cmp ge true false %15 %11", "cmp le true false %11 %15", 1);
    for (groups, n) in [(2, 0), (2, 53), (2, 64), (1, 53), (2, 53)] {
        let mut reference = None;
        for src in [KIR, PTX, AIR, &less, &at_most] {
            let m = compiler.parse(src).expect("parse");
            let report = compiler
                .evaluate(
                    &m,
                    Some("VecAdd_kernel"),
                    &case(n, groups),
                    FloatMode::G13,
                    OPT,
                    None,
                )
                .expect("all buffers agree");
            assert!(report.metrics.launch_specialized);
            assert_eq!(report.simulation.max_ulp, 0);
            let ops = decode_program(&report.metrics.tier1_binary.code).expect("decode");
            assert_eq!(
                ops.iter()
                    .any(|op| matches!(op, AgxInst::ICmpGeBranch { .. })),
                n < groups * 32
            );
            let result = (
                report.metrics.silicon.code,
                report.metrics.silicon.usc_descriptor,
                report.cpu.output,
            );
            assert_eq!(reference.get_or_insert_with(|| result.clone()), &result);
        }
    }
    assert_eq!(compiler.stats().compile_hits, 5);
}

#[test]
fn ptx_reductions_and_matrices_require_the_full_resident_payloads() {
    use agx_codegen::access::prove_xyz_access;

    let compiler = Compiler::default();
    let scaling = include_str!("../../../benchmarks/cuda/workloads/scaling.ptx");
    let blocked = include_str!("../../../benchmarks/cuda/workloads/blocked.ptx");
    for (name, sizes, batch) in [
        ("row_sum", &[256, 16384, 32768][..], false),
        ("row_sum", &[16384, 262144][..], true),
        ("gemm", &[32, 64, 128][..], false),
        ("gemm4", &[32, 64, 128][..], false),
    ] {
        let matrix = name != "row_sum";
        let module = compiler
            .parse(if name == "gemm4" { blocked } else { scaling })
            .expect("PTX");
        for &n in sizes {
            let width = if batch { 256 } else { n };
            let words = if matrix { n * n } else { n };
            let groups = words
                / match name {
                    "gemm" => 256,
                    "gemm4" => 1024,
                    _ => width,
                };
            let launch = Launch {
                grid: [groups, 1, 1],
                block: [256, 1, 1],
                ..Default::default()
            };
            let input = words as usize * 4;
            let output = if matrix { input } else { groups as usize * 4 };
            let y = 768 + input;
            let z = y + input + 512;
            let args = [
                ArenaArg::Offset(256),
                ArenaArg::Offset(y),
                ArenaArg::Offset(z),
                ArenaArg::Word(width),
            ];
            let (mut m, bindings) = compiler
                .compile_arena(&module, name, launch, z + output + 256, &args, OPT)
                .expect("compile");
            let prove = |code: &agx_codegen::SiliconBinary| {
                prove_xyz_access(&m.tier1_binary, code, &bindings.0, groups, 256)
            };
            let bounds = prove(&m.silicon).expect("prove access");
            let expected = [input, if matrix { input } else { 0 }, output].map(|size| size as u64);
            assert_eq!(
                [bounds.read_x, bounds.read_y, bounds.write_z],
                expected,
                "{name} {n}"
            );
            assert!(bounds.fits(expected));
            for i in 0..3 {
                if expected[i] != 0 {
                    let mut short = expected;
                    short[i] -= 1;
                    assert!(!bounds.fits(short));
                }
            }
            m.silicon.code[0] ^= 1;
            assert!(prove(&m.silicon).is_none());
        }
    }
}

#[test]
fn unproven_bounds_and_noncanonical_indices_keep_the_original_path() {
    let compiler = Compiler::default();
    for (src, n) in [
        (KIR.to_owned(), u32::MAX),
        (AIR.to_owned(), u32::MAX),
        (KIR.replacen("load gpu relaxed", "load cta relaxed", 1), 53),
        (KIR.replace("special ctaid.x", "special tid.x"), 53),
        (KIR.replace("cmp ge true false", "cmp gt true false"), 53),
    ] {
        let m = compiler.parse(&src).expect("parse");
        let built = compiler
            .compile(&m, Some("VecAdd_kernel"), Some(&case(n, 2)), OPT)
            .expect("generic");
        assert!(!built.metrics.launch_specialized);
    }
}
