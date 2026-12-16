// SPDX-License-Identifier: MIT OR Apache-2.0
use agx_codegen::{FpPolicy, SchedulePolicy, ScoreboardPolicy};
use kir_eval::{CacheStats, Compiler, FloatMode, OptLevel, load_case};
use std::sync::{Arc, Barrier};

const SAXPY: &str = include_str!("../../../examples/kir/saxpy.kir");
const CASE: &str = include_str!("../../../examples/kir/saxpy.case.json");
const ADD: &str = include_str!("../../../examples/kir/vec_add.kir");
const OPT: OptLevel = OptLevel::O3 {
    schedule: None,
    fp_policy: FpPolicy::Strict,
    scoreboard: ScoreboardPolicy::BatchSlotZero,
};

#[test]
fn concurrent_requests_share_one_parse_and_one_build() {
    let compiler = Compiler::default();
    let barrier = Barrier::new(8);
    let case = load_case(CASE).expect("case");
    let results = std::thread::scope(|scope| {
        let threads: Vec<_> = (0..8)
            .map(|_| {
                scope.spawn(|| {
                    barrier.wait();
                    let module = compiler.parse(SAXPY).expect("parse");
                    compiler
                        .compile(&module, None, Some(&case), OPT)
                        .expect("compile")
                })
            })
            .collect();
        threads
            .into_iter()
            .map(|t| t.join().expect("worker"))
            .collect::<Vec<_>>()
    });
    assert_eq!(results.iter().filter(|r| !r.cache_hit).count(), 1);
    assert!(
        results
            .iter()
            .all(|r| Arc::ptr_eq(&r.metrics, &results[0].metrics))
    );
    assert_eq!(
        compiler.stats(),
        CacheStats {
            parse_hits: 7,
            parse_misses: 1,
            compile_hits: 7,
            compile_misses: 1
        }
    );
}

#[test]
fn same_name_different_code_parameters_or_options_do_not_alias() {
    let compiler = Compiler::default();
    let original = compiler.parse(SAXPY).expect("original");
    let modified = compiler
        .parse(&SAXPY.replace("%5 %22 %25", "%5 %25 %22"))
        .expect("changed arithmetic");
    let case = load_case(CASE).expect("case");
    let compile = |module, input: Option<&kir_eval::CaseSpec>, opt| {
        compiler
            .compile(module, Some("saxpy"), input, opt)
            .expect("compile")
    };
    let first = compile(&original, Some(&case), OPT);
    assert!(!first.cache_hit);
    assert!(compile(&original, Some(&case), OPT).cache_hit);
    let changed = compile(&modified, Some(&case), OPT);
    assert!(!changed.cache_hit);
    assert_ne!(first.metrics.silicon.code, changed.metrics.silicon.code);
    assert!(!compile(&original, None, OPT).cache_hit);
    for other in [
        CASE.replace("\"u32\":12", "\"u32\":11"),
        CASE.replace("\"f32\":2.0", "\"f32\":0.0"),
    ] {
        assert!(
            !compile(
                &original,
                Some(&load_case(&other).expect("new params")),
                OPT
            )
            .cache_hit
        );
    }
    let mut launch = case.launch();
    launch.block = [4, 2, 1];
    assert!(!compile(&original, Some(&case.with_launch(launch)), OPT).cache_hit);
    launch.dynamic_shared = 256;
    assert!(!compile(&original, Some(&case.with_launch(launch)), OPT).cache_hit);
    for (schedule, fp_policy, scoreboard) in [
        (
            Some(SchedulePolicy::LoadHoist),
            FpPolicy::Strict,
            ScoreboardPolicy::BatchSlotZero,
        ),
        (None, FpPolicy::Contract, ScoreboardPolicy::BatchSlotZero),
        (None, FpPolicy::Strict, ScoreboardPolicy::DualSlot),
    ] {
        assert!(
            !compile(
                &original,
                Some(&case),
                OptLevel::O3 {
                    schedule,
                    fp_policy,
                    scoreboard
                }
            )
            .cache_hit
        );
    }
    assert!(compile(&original, Some(&case), OPT).cache_hit);
}

#[test]
fn a_hit_reexecutes_both_models_and_enforces_new_checks() {
    let compiler = Compiler::default();
    let module = compiler.parse(SAXPY).expect("parse");
    let case = load_case(CASE).expect("case");
    let before = compiler
        .evaluate(&module, None, &case, FloatMode::G13, OPT, None)
        .expect("original");
    let changed = CASE.replace("[0.0,1.0,16]", "[1.0,1.0,16]");
    let bad = load_case(&changed).expect("outdated reference");
    let error = compiler
        .evaluate(&module, None, &bad, FloatMode::G13, OPT, None)
        .expect_err("wrong output");
    assert_eq!(error.stage, "interp");
    let unchecked = changed.split_once(",\"check\"").expect("check").0;
    let input = load_case(&format!("{unchecked}}}")).expect("new data");
    let after = compiler
        .evaluate(&module, None, &input, FloatMode::G13, OPT, None)
        .expect("updated result");
    assert_eq!(compiler.stats().compile_hits, 1);
    assert_eq!(after.metrics.compile_us, 0);
    assert!(after.simulation.ok);
    assert_ne!(before.cpu.output, after.cpu.output);
    assert!(
        compiler
            .evaluate(
                &module,
                None,
                &input,
                FloatMode::G13,
                OPT,
                Some(&before.cpu.output)
            )
            .is_err()
    );
}

#[test]
fn eviction_recency_clear_and_bypass_are_session_local() {
    let mut compiler = Compiler::new(2);
    let third = ADD.replace("kernel vec_add", "kernel other");
    let build = |c: &Compiler, src| {
        let module = c.parse(src).expect("parse");
        c.compile(&module, None, None, OptLevel::O0).expect("build")
    };
    let first = build(&compiler, ADD);
    assert!(!build(&compiler, SAXPY).cache_hit);
    assert!(build(&compiler, ADD).cache_hit);
    assert!(!build(&compiler, &third).cache_hit);
    assert!(build(&compiler, ADD).cache_hit);
    assert!(!build(&compiler, SAXPY).cache_hit);
    assert_eq!(compiler.stats().parse_hits, 2);
    compiler.clear();
    assert_eq!(compiler.stats(), CacheStats::default());
    let rebuilt = build(&compiler, ADD);
    assert!(!rebuilt.cache_hit);
    assert_eq!(first.metrics.silicon, rebuilt.metrics.silicon);
    let bypass = Compiler::new(0);
    for _ in 0..2 {
        assert!(!build(&bypass, ADD).cache_hit);
        assert!(compiler.parse("kir 1\nbroken").is_err());
    }
    assert_eq!(bypass.stats().parse_misses, 2);
    assert_eq!(compiler.stats().parse_misses, 3);
}

#[test]
fn separate_entries_ptx_and_owned_mutations_use_exact_ir() {
    let compiler = Compiler::default();
    let src = format!("{ADD}{}", SAXPY.trim_start_matches("kir 1\n"));
    let parsed = compiler.parse(&src).expect("two entries");
    let build = |m: &kir::ir::Module, entry| {
        compiler
            .compile(m, entry, None, OptLevel::O0)
            .expect("compile")
    };
    assert!(!build(&parsed, None).cache_hit);
    assert!(!build(&parsed, Some("saxpy")).cache_hit);
    assert!(build(&parsed, Some("vec_add")).cache_hit);
    // Mutations evaluated by search are independent of the cached source Arc.
    let mut owned = (*parsed).clone();
    assert!(build(&owned, None).cache_hit);
    let sum = owned.kernels[0].blocks[0]
        .insts
        .iter_mut()
        .find(|i| i.results.first().is_some_and(|d| d.id.0 == 22))
        .expect("add");
    sum.args[1] = sum.args[0];
    assert!(!build(&owned, None).cache_hit);
    assert!(build(&owned, None).cache_hit);
    assert!(build(&parsed, None).cache_hit);
    owned.kernels[0].blocks.clear();
    let misses = compiler.stats().compile_misses;
    for _ in 0..2 {
        assert!(compiler.compile(&owned, None, None, OptLevel::O0).is_err());
    }
    assert_eq!(compiler.stats().compile_misses, misses + 2);

    let ptx = ".version 7.0\n.target sm_80\n.address_size 64\n.visible .entry tiny() { ret; }";
    let module = compiler.parse(ptx).expect("PTX");
    assert!(Arc::ptr_eq(&module, &compiler.parse(ptx).expect("PTX hit")));
    assert!(!build(&module, None).cache_hit);
    assert!(build(&module, None).cache_hit);
}

#[cfg(feature = "o3-launch")]
#[test]
fn specialized_reductions_reuse_only_the_right_bound() {
    let compiler = Compiler::default();
    let module = compiler
        .parse(include_str!(
            "../../../benchmarks/cuda/workloads/scaling.kir"
        ))
        .expect("scaling module");
    let build = |width| {
        let input = format!(
            r#"{{"block":[256,1,1],"bufs":{{"x":{{"zeros":131072}},"y":{{"zeros":4}},"z":{{"zeros":4}}}},"params":[{{"buf":"x"}},{{"buf":"y"}},{{"buf":"z"}},{{"u32":{width}}}]}}"#
        );
        let case = load_case(&input).expect("row");
        compiler
            .compile(&module, Some("row_sum"), Some(&case), OPT)
            .expect("compile")
    };
    let a = build(256);
    let b = build(16384);
    assert!(!a.cache_hit && !b.cache_hit);
    assert!(a.metrics.launch_specialized);
    assert_ne!(a.metrics.silicon.code, b.metrics.silicon.code);
    assert!(Arc::ptr_eq(&a.metrics, &build(256).metrics));
    assert!(Arc::ptr_eq(&b.metrics, &build(16384).metrics));
}
