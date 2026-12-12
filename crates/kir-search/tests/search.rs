// SPDX-License-Identifier: MIT OR Apache-2.0
use kir_eval::{FloatMode, OptLevel, load_case, parse_module_auto};
use kir_search::{
    LiveResult, SearchOptions, Seed, ValidationStatus,
    archive::{self, Archive, ArchiveState, Trial},
    batch::{CandidateInput, evaluate_batch, mark_pareto_front},
    evolve, promote_elites,
};

const SAXPY: &str = include_str!("../../../examples/kir/saxpy.kir");
const CASE: &str = include_str!("../../../examples/kir/saxpy.case.json");

fn seed() -> Seed {
    let (module, _) = parse_module_auto(SAXPY).expect("module");
    Seed::new("saxpy", module, Some("saxpy")).expect("seed")
}

fn measurement(ns: u64) -> LiveResult {
    LiveResult {
        ok: true,
        guards: true,
        live_ulp: 0,
        mismatches: 0,
        min_ns: ns,
        p50_ns: ns,
        p90_ns: ns,
        wall_us: 1,
    }
}

#[test]
fn deterministic_search_keeps_only_verified_measured_elites() {
    let case = load_case(CASE).expect("case");
    let options = SearchOptions {
        generations: 4,
        population: 10,
        seed: 7,
        ..Default::default()
    };
    let first = evolve(&[seed()], &case, options).expect("offline search");
    let mut second = evolve(
        &[seed()],
        &case,
        SearchOptions {
            retain_outputs: true,
            ..options
        },
    )
    .expect("repeat");
    assert_eq!(first.total_evals, 45);
    assert_eq!(
        first.valid_evals + first.fail_hist.values().sum::<usize>(),
        first.total_evals
    );
    assert_eq!(first.unique, second.unique);
    assert_eq!(first.elites.len(), second.elites.len());
    assert!(first.elites.len() >= 2);
    for (a, b) in first.elites.iter().zip(&second.elites) {
        assert_eq!(a.metrics.code_hash, b.metrics.code_hash);
        assert_eq!(a.genome.lineage, b.genome.lineage);
        assert!(b.uniform_template.is_some() && b.cpu_global.is_some());
        assert_eq!(a.status, ValidationStatus::SimulatorVerified);
    }
    let bad = LiveResult {
        guards: false,
        ..measurement(1)
    };
    let mut failed = first.elites;
    assert!(promote_elites(&mut failed, vec![bad.clone()]).is_err());
    let expected = second.elites[1].metrics.code_hash;
    let passed = promote_elites(&mut second.elites, vec![bad, measurement(1000)]).expect("mixed");
    assert_eq!(passed, 1);
    assert_eq!(second.elites[0].status, ValidationStatus::HardwareVerified);
    assert_eq!(second.elites[0].metrics.code_hash, expected);
    assert!(evolve(&[], &case, options).is_err());
    assert!(
        evolve(
            &[seed()],
            &case,
            SearchOptions {
                islands: 0,
                ..options
            }
        )
        .is_err()
    );
}

#[test]
fn batch_keeps_first_duplicate_and_compares_only_matching_units() {
    let case = load_case(CASE).expect("case");
    let alternate = SAXPY.replace("%26:f32 = alu fma false false rne false false %5 %22 %25",
        "%26:f32 = alu mul false false rne false false %5 %22\n  %27:f32 = alu add false false rne false false %26 %25")
        .replace("= store gpu relaxed %24 %26","= store gpu relaxed %24 %27");
    let candidates = vec![
        CandidateInput::new("first", SAXPY),
        CandidateInput::new("duplicate", SAXPY),
        CandidateInput::new("split", alternate),
        CandidateInput::new("bad", "kir 1\nbroken"),
    ];
    let mut report = evaluate_batch(
        candidates,
        None,
        Some(&case),
        FloatMode::G13,
        OptLevel::O0,
        false,
    )
    .expect("batch");
    assert_eq!((report.valid_count, report.dups), (3, 1));
    assert_eq!(report.fail_hist.get("parse"), Some(&1));
    let items = &mut report.survivors;
    assert_eq!(items.len(), 2);
    assert!(items.iter().any(|e| e.id == "first" && e.dup_count == 2));
    items[1].live = Some(measurement(100_000));
    mark_pareto_front(items);
    assert!(items.iter().all(|e| e.pareto));
    items[1].live = Some(LiveResult {
        ok: false,
        ..measurement(1)
    });
    mark_pareto_front(items);
    assert!(items[0].pareto && !items[1].pareto);
}

#[test]
fn archive_requires_complete_trials_and_persists_only_accepted_results()
-> Result<(), Box<dyn std::error::Error>> {
    let dir = std::env::temp_dir().join(format!(
        "kir-search-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)?
            .as_nanos()
    ));
    std::fs::create_dir(&dir)?;
    let mode = FloatMode::G13;
    let case = load_case(CASE)?;
    archive::initialize(&dir, &seed(), &case, mode, OptLevel::O0, 2)?;
    assert!(Archive::open(&dir, FloatMode::Ptx, None).is_err());
    let prepare = || {
        Archive::open(&dir, mode, None)?.prepare(
            vec![CandidateInput::new("copy", SAXPY)],
            None,
            OptLevel::O0,
            Some(1),
            1,
        )
    };
    let round = prepare()?;
    assert_eq!(round.candidates_to_measure().len(), 1);
    assert!(round.finish(&[]).is_err());
    assert_eq!(ArchiveState::load(&dir)?.round, 0);
    let rejected = prepare()?.finish(&[Trial::Rejected])?;
    assert_eq!(rejected.accepted, 0);
    assert_eq!(rejected.fail_hist.get("live_verify"), Some(&1));
    let accepted = Archive::open(&dir, mode, Some(case))?.ingest(
        vec![CandidateInput::new("new", SAXPY)],
        None,
        OptLevel::O0,
        Some(1),
    )?;
    assert_eq!(accepted.accepted, 1);
    assert_eq!(archive::sample(&dir, Some(1), 1, Some(7))?.parent.id, "new");
    assert_eq!(ArchiveState::load(&dir)?.elites.len(), 2);
    std::fs::remove_dir_all(dir)?;
    Ok(())
}
