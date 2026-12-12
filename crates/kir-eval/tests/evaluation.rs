// SPDX-License-Identifier: MIT OR Apache-2.0
use kir_eval::{FloatMode, OptLevel, evaluate, evaluate_cpu, load_case, parse_module_auto};

const VEC_ADD: &str = include_str!("../../../examples/kir/vec_add.kir");
const CASE: &str = include_str!("../../../examples/kir/vec_add.case.json");

#[test]
fn evaluation_keeps_both_binaries_and_reports_side_effects() {
    let (module, format) = parse_module_auto(VEC_ADD).expect("KIR");
    assert_eq!(format, "kir");
    let case = load_case(CASE).expect("load case");
    let opt = OptLevel::O2 { unroll_factor: 4 };
    let report =
        evaluate(&module, Some("vec_add"), &case, FloatMode::G13, opt, None).expect("evaluate");
    assert_eq!(report.cpu.check.expect("named check").max_ulp, 0);
    assert_eq!(report.simulation.max_ulp, 0);
    assert_eq!(report.uniforms.1, [0, 8, 16]);
    assert!(!report.metrics.tier1_binary.code.is_empty());
    assert_eq!(report.metrics.silicon.code.len(), report.metrics.si_bytes);
    let source = VEC_ADD.replace("  ret", "  = store gpu relaxed %17 %22\n  ret");
    let (bad, _) = parse_module_auto(&source).expect("valid KIR");
    let error = evaluate(
        &bad,
        None,
        &case,
        FloatMode::G13,
        opt,
        Some(&report.cpu.output),
    )
    .expect_err("stray store");
    assert_eq!(error.stage, "interp");
    let mismatch = error.comparison.expect("mismatch");
    assert_eq!(mismatch.mismatches, 8);
    assert_eq!(mismatch.first.expect("first").buffer, "a");
}

#[test]
fn unchecked_cpu_execution_and_baseline_equivalence_are_distinct() {
    let (module, _) = parse_module_auto(VEC_ADD).expect("module");
    let case = load_case(r#"{"bufs":{"a":{"f32":[1]},"b":{"f32":[2]},"c":{"zeros":4}},"params":[{"buf":"a"},{"buf":"b"},{"buf":"c"}]}"#).expect("case");
    let cpu = evaluate_cpu(&module, &module.kernels[0], &case, FloatMode::G13, None).expect("CPU");
    assert!(cpu.check.is_none());
    let result = evaluate(
        &module,
        None,
        &case,
        FloatMode::G13,
        OptLevel::O0,
        Some(&cpu.output),
    )
    .expect("baseline");
    assert!(result.cpu.check.expect("full comparison").ok);
    let error = evaluate(
        &module,
        None,
        &case,
        FloatMode::G13,
        OptLevel::O0,
        Some(case.initial_memory()),
    )
    .expect_err("wrong baseline");
    assert_eq!(
        error
            .comparison
            .expect("report")
            .first
            .expect("mismatch")
            .buffer,
        "c"
    );
}
