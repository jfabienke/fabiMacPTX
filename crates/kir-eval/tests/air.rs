// SPDX-License-Identifier: MIT OR Apache-2.0
use agx_codegen::{FpPolicy, ScoreboardPolicy};
use kir_eval::{Compiler, FloatMode, OptLevel, evaluate, load_case, parse_module_auto};

const AIR: &str = include_str!("../../../examples/air/pointwise.ll");
const SCALING: &str = include_str!("../../../benchmarks/cuda/workloads/scaling.ll");
const STRICT: OptLevel = OptLevel::O3 {
    schedule: None,
    fp_policy: FpPolicy::Strict,
    scoreboard: ScoreboardPolicy::RoundRobin,
};

#[test]
fn air_saxpy_preserves_inactive_lanes_and_reuses_the_compiler_cache() {
    let compiler = Compiler::default();
    let case = load_case(include_str!("../../../examples/air/saxpy.case.json")).expect("case");
    for _ in 0..2 {
        let m = compiler.parse(AIR).expect("AIR");
        let report = compiler
            .evaluate(&m, Some("saxpy"), &case, FloatMode::G13, STRICT, None)
            .expect("guarded saxpy");
        assert_eq!(report.cpu.check.expect("expected data").max_ulp, 0);
        assert_eq!(report.simulation.max_ulp, 0);
    }
    assert_eq!(compiler.stats().parse_hits, 1);
    assert_eq!(compiler.stats().compile_hits, 1);
}

#[test]
fn scaling_kernels_execute_their_loops_and_collectives() {
    let (module, format) = parse_module_auto(SCALING).expect("scaling AIR");
    assert_eq!(format, "air");
    // All products and partial sums below are exactly representable in FP32.
    for (name, width, elements, threads, outputs, value) in [
        ("VecAdd_kernel", 32, 32, 32, 32, 5),
        ("fma_serial", 32, 32, 32, 32, 770),
        ("fma_four", 32, 32, 32, 32, 416),
        ("row_sum", 512, 512, 256, 1, 1024),
        ("gemm", 8, 64, 64, 64, 48),
        ("gemm4", 8, 64, 16, 64, 48),
    ] {
        let expected = vec![value; outputs];
        let case = load_case(&format!(r#"{{
            "grid":[1,1,1],"block":[{threads},1,1],"buffer_guards":true,
            "bufs":{{"x":{{"f32_fill":[2,{elements}]}},"y":{{"f32_fill":[3,{elements}]}},"z":{{"zeros":{bytes}}}}},
            "params":[{{"buf":"x"}},{{"buf":"y"}},{{"buf":"z"}},{{"u32":{width}}}],
            "check":{{"buf":"z","max_ulp":0,"f32":{expected:?}}}
        }}"#, bytes=outputs*4)).expect("fixture");
        let result = evaluate(&module, Some(name), &case, FloatMode::G13, STRICT, None);
        assert!(result.is_ok(), "{name}: {:?}", result.err());
        let report = result.expect("evaluate");
        assert_eq!(report.cpu.check.expect("oracle").max_ulp, 0, "{name}");
        assert_eq!(report.simulation.max_ulp, 0, "{name}");
        assert!(!report.metrics.silicon.code.is_empty());
    }
}
