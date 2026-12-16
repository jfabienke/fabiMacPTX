// SPDX-License-Identifier: MIT OR Apache-2.0
//! Multi-island MAP-Elites with UCB1 mutation selection.
use crate::mutate::{Genome, Rng, Ucb1Bandit, crossover_genomes, mutate_genome_with_arm};
use crate::{LiveResult, parallel_map};
use agx_codegen::{OptLevel, OptTune, SchedulePolicy, ScoreboardPolicy};
use kir::ir::Module;
use kir_eval::{
    CacheStats, CaseSpec, CompileMetrics, Compiler, EvalError, FloatMode, select_kernel,
};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct NicheKey {
    pub reg_grp: u8,
    pub sh_bucket: u8,
    pub wait_bucket: u8,
    pub blk_bucket: u8,
}

impl NicheKey {
    pub(crate) fn from_metrics(m: &CompileMetrics, block_x: u32, tune_block: bool) -> Self {
        let sh_bucket = if m.shared_bytes == 0 {
            0
        } else if m.shared_bytes <= 4096 {
            1
        } else if m.shared_bytes <= 16_384 {
            2
        } else {
            3
        };
        let wait_bucket = u8::try_from(m.mix.wait.min(8)).unwrap_or(8);
        let blk_bucket = if tune_block {
            u8::try_from((block_x / 32).min(32)).unwrap_or(32)
        } else {
            0
        };
        Self {
            reg_grp: m.occ.reg_groups,
            sh_bucket,
            wait_bucket,
            blk_bucket,
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ValidationStatus {
    SimulatorVerified,
    HardwareVerified,
    Rejected,
}

#[derive(Clone, Debug)]
pub struct EvaluatedElite {
    pub genome: Genome,
    pub metrics: CompileMetrics,
    pub niche: NicheKey,
    pub grid: [u32; 3],
    pub block: [u32; 3],
    pub uniform_template: Option<kir_eval::LaunchBindings>,
    pub cpu_global: Option<Arc<[u8]>>,
    pub status: ValidationStatus,
    pub live: Option<LiveResult>,
}

struct IslandArchive {
    cells: BTreeMap<NicheKey, EvaluatedElite>,
    select_counts: BTreeMap<NicheKey, u64>,
}

impl IslandArchive {
    fn new() -> Self {
        Self {
            cells: BTreeMap::new(),
            select_counts: BTreeMap::new(),
        }
    }

    fn insert_if_better(&mut self, elite: EvaluatedElite) -> bool {
        let replace = match self.cells.get(&elite.niche) {
            None => true,
            Some(incumbent) => elite.static_rank_key() < incumbent.static_rank_key(),
        };
        if replace {
            self.cells.insert(elite.niche, elite);
        }
        replace
    }

    /// ShinkaEvolve-style inverse-visit novelty-weighted parent sampling over occupied cells.
    fn sample_novelty_weighted(&mut self, rng: &mut Rng) -> Option<NicheKey> {
        if self.cells.is_empty() {
            return None;
        }
        let mut keys: Vec<(NicheKey, f64)> = Vec::with_capacity(self.cells.len());
        let mut total_w = 0.0f64;
        for &k in self.cells.keys() {
            let visits = self.select_counts.get(&k).copied().unwrap_or(0);
            let w = 1.0 / (1.0 + (visits as f64));
            total_w += w;
            keys.push((k, w));
        }
        let mut pick = rng.gen_f64() * total_w;
        let mut chosen = keys[0].0;
        for (k, w) in keys {
            if pick <= w {
                chosen = k;
                break;
            }
            pick -= w;
        }
        *self.select_counts.entry(chosen).or_insert(0) += 1;
        Some(chosen)
    }

    fn best_clone(&self) -> Option<EvaluatedElite> {
        self.cells
            .values()
            .min_by_key(|e| e.static_rank_key())
            .cloned()
    }
}

impl EvaluatedElite {
    pub fn static_rank_key(&self) -> (u64, u8, usize, usize, u64) {
        (
            self.metrics.est_cycles,
            self.metrics.gprs,
            self.metrics.si_bytes,
            self.metrics.mix.wait,
            self.metrics.stall_cycles,
        )
    }
}

fn evaluate_genome(
    compiler: &Compiler,
    genome: Genome,
    base_case: &CaseSpec,
    options: SearchOptions,
    baseline_ref: Option<&[u8]>,
) -> Result<EvaluatedElite, EvalError> {
    let mut launch = base_case.launch();
    if let Some(bx) = genome.block_x {
        let total = launch.grid[0].saturating_mul(launch.block[0]);
        if total > 0 && bx > 0 {
            launch.block[0] = bx;
            launch.grid[0] = total.div_ceil(bx);
        }
    }
    let result = compiler.evaluate(
        &genome.module,
        Some(&genome.kernel_name),
        &base_case.with_launch(launch),
        options.mode,
        OptLevel::Custom(genome.tune),
        baseline_ref,
    )?;
    let niche = NicheKey::from_metrics(&result.metrics, launch.block[0], options.tune_block);
    Ok(EvaluatedElite {
        genome,
        metrics: result.metrics,
        niche,
        grid: launch.grid,
        block: launch.block,
        uniform_template: options.retain_outputs.then_some(result.uniforms),
        cpu_global: (baseline_ref.is_none() || options.retain_outputs)
            .then(|| result.cpu.output.into()),
        status: ValidationStatus::SimulatorVerified,
        live: None,
    })
}

/// A module and selected entry. Different seeds may select different entries.
pub struct Seed {
    id: String,
    module: Module,
    entry: String,
}

impl Seed {
    pub fn id(&self) -> &str {
        &self.id
    }
    pub fn module(&self) -> &Module {
        &self.module
    }
    pub fn entry(&self) -> &str {
        &self.entry
    }

    /// Select a named entry or default to the first kernel.
    pub fn new(
        id: impl Into<String>,
        module: Module,
        entry: Option<&str>,
    ) -> Result<Self, EvalError> {
        module
            .verify()
            .map_err(|e| EvalError::new("verify", e.to_string()))?;
        let entry = select_kernel(&module, entry)
            .map_err(|e| EvalError::new("kernel", e))?
            .name
            .clone();
        Ok(Self {
            id: id.into(),
            module,
            entry,
        })
    }
}

#[derive(Clone, Copy, Debug)]
pub struct SearchOptions {
    pub generations: usize,
    pub population: usize,
    pub islands: usize,
    pub migrate_every: usize,
    pub seed: u64,
    pub tune_block: bool,
    pub mode: FloatMode,
    /// Keep reference memory and uniform templates for a subsequent measured run.
    pub retain_outputs: bool,
}
impl Default for SearchOptions {
    fn default() -> Self {
        Self {
            generations: 10,
            population: 16,
            islands: 3,
            migrate_every: 4,
            seed: 42,
            tune_block: false,
            mode: FloatMode::G13,
            retain_outputs: false,
        }
    }
}

#[derive(Debug)]
pub struct SearchReport {
    pub cache: CacheStats,
    pub baseline: EvaluatedElite,
    pub elites: Vec<EvaluatedElite>,
    pub total_evals: usize,
    pub valid_evals: usize,
    pub unique: usize,
    pub migrations: usize,
    pub fail_hist: BTreeMap<&'static str, usize>,
    pub bandit: Ucb1Bandit,
}

/// Search offline, requiring every candidate to match the first seed on this case.
/// No hardware speedup is implied by the static ranking.
pub fn evolve(
    seeds: &[Seed],
    case: &CaseSpec,
    options: SearchOptions,
) -> Result<SearchReport, EvalError> {
    let SearchOptions {
        generations: gens,
        population: pop,
        islands: n_islands,
        migrate_every,
        seed,
        tune_block,
        ..
    } = options;
    if !(1..=500).contains(&gens)
        || !(2..=256).contains(&pop)
        || !(1..=8).contains(&n_islands)
        || !(1..=100).contains(&migrate_every)
    {
        return Err(EvalError::new(
            "args",
            "expected 1..=500 generations, 2..=256 population, 1..=8 islands and 1..=100 migration interval",
        ));
    }
    let base = seeds
        .first()
        .ok_or_else(|| EvalError::new("seed", "no seed kernels found"))?;
    let mut rng = Rng::new(seed);
    let compiler = Compiler::default();
    let baseline = evaluate_genome(
        &compiler,
        Genome {
            module: base.module.clone(),
            kernel_name: base.entry.clone(),
            tune: OptTune::default(),
            block_x: None,
            lineage: format!("base:{}", base.id),
        },
        case,
        options,
        None,
    )
    .map_err(|mut e| {
        e.message = format!(
            "baseline seed failed verification/eval/codegen: {}",
            e.message
        );
        e
    })?;
    let baseline_ref = baseline
        .cpu_global
        .as_deref()
        .ok_or_else(|| EvalError::new("interp", "missing seed output"))?;
    let mut islands: Vec<IslandArchive> = (0..n_islands).map(|_| IslandArchive::new()).collect();
    let mut bandit = Ucb1Bandit::new(tune_block);
    let mut unique_hashes: BTreeSet<u64> = BTreeSet::new();
    let mut total_evals: usize = 1;
    let mut valid_evals: usize = 1;
    let mut migrations: usize = 0;
    let mut fail_hist: BTreeMap<&'static str, usize> = BTreeMap::new();

    unique_hashes.insert(baseline.metrics.code_hash);
    for isl in &mut islands {
        isl.insert_if_better(baseline.clone());
    }

    // 2. Generation 0: diversify all input seeds across distinct OptTune presets & islands.
    let presets = [
        OptTune {
            schedule: SchedulePolicy::LoadHoist,
            scoreboard: ScoreboardPolicy::BatchSlotZero,
            ..OptTune::default()
        },
        OptTune {
            schedule: SchedulePolicy::MinRegPressure,
            scoreboard: ScoreboardPolicy::DualSlot,
            ..OptTune::default()
        },
        OptTune {
            schedule: SchedulePolicy::ProgramOrder,
            scoreboard: ScoreboardPolicy::BatchSlotZero,
            ..OptTune::default()
        },
        OptTune {
            coalesce_moves: false,
            scoreboard: ScoreboardPolicy::BatchSlotZero,
            ..OptTune::default()
        },
    ];
    let mut gen0: Vec<(Genome, usize, Option<usize>)> = Vec::new();
    for (si, seed) in seeds.iter().enumerate() {
        let Seed {
            module: m,
            id,
            entry: kname,
        } = seed;
        for (pi, &tune) in presets.iter().enumerate() {
            let target_island = (si + pi) % n_islands;
            gen0.push((
                Genome {
                    module: m.clone(),
                    kernel_name: kname.clone(),
                    tune,
                    block_x: None,
                    lineage: format!("{id}>preset{pi}"),
                },
                target_island,
                None,
            ));
        }
    }

    let eval_batch_parallel = |batch: Vec<(Genome, usize, Option<usize>)>| {
        parallel_map(batch, |(genome, island, arm)| {
            (
                island,
                arm,
                evaluate_genome(&compiler, genome, case, options, Some(baseline_ref))
                    .map_err(|e| e.stage),
            )
        })
    };
    fn ingest(
        outcomes: Vec<(usize, Option<usize>, Result<EvaluatedElite, &'static str>)>,
        islands: &mut [IslandArchive],
        bandit: &mut Ucb1Bandit,
        unique_hashes: &mut BTreeSet<u64>,
        total_evals: &mut usize,
        valid_evals: &mut usize,
        fail_hist: &mut BTreeMap<&'static str, usize>,
    ) {
        for (isl_idx, arm_idx, res) in outcomes {
            *total_evals += 1;
            let reward = match res {
                Ok(elite) => {
                    *valid_evals += 1;
                    let is_novel = unique_hashes.insert(elite.metrics.code_hash);
                    let improved = islands[isl_idx].insert_if_better(elite);
                    if improved {
                        1.0
                    } else if is_novel {
                        0.25
                    } else {
                        0.0
                    }
                }
                Err(stage) => {
                    *fail_hist.entry(stage).or_insert(0) += 1;
                    0.0
                }
            };
            if let Some(arm) = arm_idx {
                bandit.record(arm, reward);
            }
        }
    }

    ingest(
        eval_batch_parallel(gen0)?,
        &mut islands,
        &mut bandit,
        &mut unique_hashes,
        &mut total_evals,
        &mut valid_evals,
        &mut fail_hist,
    );

    // 3. Main Multi-Island MAP-Elites + UCB1 Bandit + Novelty-Weighted Sampling loop.
    for gen_idx in 0..gens {
        let mut offspring: Vec<(Genome, usize, Option<usize>)> = Vec::with_capacity(pop);
        for slot in 0..pop {
            let isl_idx = slot % n_islands;
            let Some(pa_key) = islands[isl_idx].sample_novelty_weighted(&mut rng) else {
                continue;
            };
            let Some(pa) = islands[isl_idx]
                .cells
                .get(&pa_key)
                .map(|p| p.genome.clone())
            else {
                continue;
            };
            let base_child = if islands[isl_idx].cells.len() >= 2 && rng.gen_range(10) < 3 {
                match islands[isl_idx]
                    .sample_novelty_weighted(&mut rng)
                    .and_then(|k| islands[isl_idx].cells.get(&k))
                {
                    Some(pb) => crossover_genomes(&pa, &pb.genome, &mut rng),
                    None => pa,
                }
            } else {
                pa
            };
            let arm_idx = bandit.select(&mut rng);
            let mutated = mutate_genome_with_arm(&base_child, bandit.arm(arm_idx), &mut rng);
            offspring.push((mutated, isl_idx, Some(arm_idx)));
        }
        ingest(
            eval_batch_parallel(offspring)?,
            &mut islands,
            &mut bandit,
            &mut unique_hashes,
            &mut total_evals,
            &mut valid_evals,
            &mut fail_hist,
        );

        // Periodic ring migration between islands (AlphaEvolve / FunSearch island model).
        if n_islands > 1 && (gen_idx + 1).is_multiple_of(migrate_every) {
            let migrants: Vec<Option<EvaluatedElite>> =
                islands.iter().map(IslandArchive::best_clone).collect();
            for (src_i, maybe_e) in migrants.into_iter().enumerate() {
                if let Some(e) = maybe_e {
                    let dst_i = (src_i + 1) % n_islands;
                    if islands[dst_i].insert_if_better(e) {
                        migrations += 1;
                    }
                }
            }
        }
    }

    // 4. Merge all islands, deduplicate elites by `(code_hash, block_x)`, and sort by static fitness.
    let mut by_key: BTreeMap<(u64, u32), EvaluatedElite> = BTreeMap::new();
    for isl in islands {
        for elite in isl.cells.into_values() {
            let key = (elite.metrics.code_hash, elite.block[0]);
            let replace = match by_key.get(&key) {
                None => true,
                Some(existing) => elite.static_rank_key() < existing.static_rank_key(),
            };
            if replace {
                by_key.insert(key, elite);
            }
        }
    }
    let mut elites: Vec<EvaluatedElite> = by_key.into_values().collect();
    elites.sort_by_key(EvaluatedElite::static_rank_key);

    Ok(SearchReport {
        cache: compiler.stats(),
        baseline,
        elites,
        total_evals,
        valid_evals,
        unique: unique_hashes.len(),
        migrations,
        fail_hist,
        bandit,
    })
}

/// Apply caller-verified timings to a prefix of the ranked elite list, in order.
/// Remove failed candidates and keep unmeasured elites behind measured ones.
/// A complete failure of the measured prefix is an error even with other elites.
pub fn promote_elites(
    elites: &mut Vec<EvaluatedElite>,
    results: Vec<LiveResult>,
) -> Result<usize, EvalError> {
    if results.len() > elites.len() || results.is_empty() {
        return Err(EvalError::new(
            "live_verify",
            "invalid number of measured elites",
        ));
    }
    let mut passed = 0;
    for (elite, result) in elites.iter_mut().zip(results) {
        if result.passed() {
            passed += 1;
            elite.status = ValidationStatus::HardwareVerified;
            elite.live = Some(result);
        } else {
            elite.status = ValidationStatus::Rejected;
            elite.live = None;
        }
    }
    elites.retain(|e| e.status != ValidationStatus::Rejected);
    if passed == 0 {
        return Err(EvalError::new(
            "live_verify",
            "all live-tested elites failed verification",
        ));
    }
    elites.sort_by(|a, b| match (&a.live, &b.live) {
        (Some(la), Some(lb)) => la
            .p50_ns
            .cmp(&lb.p50_ns)
            .then_with(|| la.min_ns.cmp(&lb.min_ns)),
        (Some(_), None) => std::cmp::Ordering::Less,
        (None, Some(_)) => std::cmp::Ordering::Greater,
        (None, None) => a.static_rank_key().cmp(&b.static_rank_key()),
    });

    Ok(passed)
}
