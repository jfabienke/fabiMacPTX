// SPDX-License-Identifier: MIT OR Apache-2.0
//! Zero-dependency MAP-Elites Genetic Algorithm engine (`fabimacptx evolve`) for inner-loop KIR
//! and Apple G13 backend optimization, designed to pair with an outer LLM loop.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::fs;
use std::path::Path;
use std::process::ExitCode;
use std::thread;
use std::time::Instant;

use agx_codegen::{OptLevel, OptTune, SchedulePolicy, ScoreboardPolicy};
use agx_iogpu::transport::{LiveKernelInput, MAX_LIVE_BATCH_KERNELS, run_live_kir_batch};
use kir::interp::FloatMode;

use crate::case::{CaseSpec, pack_uniform_template_for_live};
use crate::json::escape;
use crate::mutate::{Genome, Rng, Ucb1Bandit, crossover_genomes, mutate_genome_with_arm};
use crate::{
    CompileMetrics, case_tg_threads, compile_for_g13, err_json, format_mix_json, load_case_opt,
    parse_module_auto, read_input, run_agx_sim_differential, run_cpu_case,
    verify_output_against_case,
};

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
struct NicheKey {
    reg_grp: u8,
    sh_bucket: u8,
    wait_bucket: u8,
    blk_bucket: u8,
}

impl NicheKey {
    fn from_metrics(m: &CompileMetrics, block_x: u32, tune_block: bool) -> Self {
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

#[derive(Clone)]
struct LiveResult {
    ok: bool,
    guards: bool,
    live_ulp: u32,
    mismatches: usize,
    min_ns: u64,
    p50_ns: u64,
    p90_ns: u64,
    wall_us: u64,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum ValidationStatus {
    SimulatorVerified,
    HardwareVerified,
    Rejected,
}

#[derive(Clone)]
struct EvaluatedElite {
    genome: Genome,
    metrics: CompileMetrics,
    niche: NicheKey,
    grid: [u32; 3],
    block: [u32; 3],
    uniform_template: Option<(Vec<u8>, Vec<usize>)>,
    cpu_global: Option<Vec<u8>>,
    status: ValidationStatus,
    live: Option<LiveResult>,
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
    fn static_rank_key(&self) -> (u64, u8, usize, usize, u64) {
        (
            self.metrics.est_cycles,
            self.metrics.gprs,
            self.metrics.si_bytes,
            self.metrics.mix.wait,
            self.metrics.stall_cycles,
        )
    }
}

fn effective_case_for_block(base: &CaseSpec, block_x: Option<u32>) -> CaseSpec {
    let Some(bx) = block_x else {
        return base.clone();
    };
    let mut c = base.clone();
    let total_x = base.launch.grid[0].saturating_mul(base.launch.block[0]);
    if total_x > 0 && bx > 0 {
        c.launch.block[0] = bx;
        c.launch.grid[0] = total_x.div_ceil(bx);
    }
    c
}

fn evaluate_genome(
    genome: Genome,
    base_case: &CaseSpec,
    mode: FloatMode,
    baseline_ref: Option<&[u8]>,
    tune_block: bool,
    need_live_prep: bool,
) -> Result<EvaluatedElite, &'static str> {
    if genome.module.verify().is_err() {
        return Err("verify");
    }
    let Some(kernel_idx) = genome.kernel_index() else {
        return Err("kernel");
    };
    let Some(kernel) = genome.module.kernels.get(kernel_idx) else {
        return Err("kernel");
    };
    let eff_case = effective_case_for_block(base_case, genome.block_x);
    let (global, _) =
        run_cpu_case(&genome.module, kernel, &eff_case, mode).map_err(|_| "interp")?;
    if eff_case.check.is_some() || baseline_ref.is_some() {
        let rep =
            verify_output_against_case(&eff_case, &global, baseline_ref).map_err(|_| "check")?;
        if !rep.ok {
            return Err("interp");
        }
    }

    let metrics = compile_for_g13(
        kernel,
        OptLevel::Custom(genome.tune),
        case_tg_threads(Some(&eff_case)),
    )
    .map_err(|_| "codegen")?;

    let sim_rep =
        run_agx_sim_differential(kernel, &metrics, &eff_case, &global).map_err(|_| "sim_diff")?;
    if !sim_rep.ok {
        return Err("sim_diff");
    }

    let uniform_template = if need_live_prep {
        Some(
            pack_uniform_template_for_live(
                kernel,
                metrics.uniform_regs,
                metrics.ntid_uniform_base,
                &eff_case,
            )
            .map_err(|_| "case")?,
        )
    } else {
        None
    };

    let niche = NicheKey::from_metrics(&metrics, eff_case.launch.block[0], tune_block);
    Ok(EvaluatedElite {
        genome,
        metrics,
        niche,
        grid: eff_case.launch.grid,
        block: eff_case.launch.block,
        uniform_template,
        cpu_global: Some(global),
        status: ValidationStatus::SimulatorVerified,
        live: None,
    })
}

fn load_seed_modules(
    source: &str,
    kernel_name: Option<&str>,
) -> Result<Vec<(String, kir::ir::Module, usize)>, String> {
    let mut raw_items: Vec<(String, String)> = Vec::new();
    let path = Path::new(source);
    if source != "-" && path.is_dir() {
        let mut files = Vec::new();
        let rd = fs::read_dir(path).map_err(|e| format!("read dir `{source}` failed: {e}"))?;
        for entry in rd {
            let p = entry.map_err(|e| format!("dir entry: {e}"))?.path();
            if p.is_file() && matches!(p.extension().and_then(|s| s.to_str()), Some("kir" | "ptx"))
            {
                files.push(p);
            }
        }
        files.sort();
        for p in files {
            let id = p
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("seed")
                .to_owned();
            let src = fs::read_to_string(&p)
                .map_err(|e| format!("read `{}` failed: {e}", p.display()))?;
            raw_items.push((id, src));
        }
    } else {
        let src = read_input(source)?;
        let id = if source == "-" {
            "seed".to_owned()
        } else {
            path.file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("seed")
                .to_owned()
        };
        raw_items.push((id, src));
    }

    if raw_items.is_empty() {
        return Err("no seed kernels found".to_owned());
    }

    let mut out = Vec::with_capacity(raw_items.len());
    for (id, src) in raw_items {
        let (module, _) =
            parse_module_auto(&src).map_err(|(stage, msg)| format!("{id} ({stage}): {msg}"))?;
        let kidx = match kernel_name {
            Some(n) => module
                .kernels
                .iter()
                .position(|k| k.name == n)
                .ok_or_else(|| format!("{id}: kernel `{n}` not found"))?,
            None => {
                if module.kernels.is_empty() {
                    return Err(format!("{id}: module contains no kernels"));
                }
                0
            }
        };
        out.push((id, module, kidx));
    }
    Ok(out)
}

fn format_tune_json(t: OptTune) -> String {
    format!(
        "{{\"unroll\":{},\"peep\":{},\"sched\":{},\"sb\":{},\"coal\":{}}}",
        t.unroll_factor,
        t.peephole,
        escape(t.schedule.as_str()),
        escape(t.scoreboard.as_str()),
        t.coalesce_moves
    )
}

fn format_elite_json(e: &EvaluatedElite, id: &str) -> String {
    let m = &e.metrics;
    let mut s = format!(
        "{{\"id\":{},\"hash\":\"{:016x}\",\"niche\":[{},{},{}],\"lineage\":{},\"tune\":{},\"blk_x\":{},\"si_b\":{},\"gprs\":{},\"reg_grp\":{},\"occ_pct\":{},\"simds\":{},\"est_cyc\":{},\"stall_cyc\":{},\"mix\":{},\"fma_fused\":{},\"dce\":{}",
        escape(id),
        m.code_hash,
        e.niche.reg_grp,
        e.niche.sh_bucket,
        e.niche.wait_bucket,
        escape(&e.genome.lineage),
        format_tune_json(e.genome.tune),
        e.block[0],
        m.si_bytes,
        m.gprs,
        m.occ.reg_groups,
        m.occ.occ_pct,
        m.occ.max_simds,
        m.est_cycles,
        m.stall_cycles,
        format_mix_json(m.mix),
        m.fma_fused,
        m.dce
    );
    if let Some(ref l) = e.live {
        let _ = write!(
            s,
            ",\"live_ok\":{},\"guards\":{},\"live_ulp\":{},\"mismatches\":{},\"min_ns\":{},\"p50_ns\":{},\"p90_ns\":{},\"wall_us\":{}",
            l.ok, l.guards, l.live_ulp, l.mismatches, l.min_ns, l.p50_ns, l.p90_ns, l.wall_us
        );
    }
    s.push('}');
    s
}

pub(crate) fn cmd_evolve(args: &[String]) -> ExitCode {
    let mut source: Option<&str> = None;
    let mut kernel_name: Option<&str> = None;
    let mut case_path: Option<&str> = None;
    let mut case_inline: Option<&str> = None;
    let mut g13_mode = true;
    let mut gens: usize = 10;
    let mut pop: usize = 16;
    let mut n_islands: usize = 3;
    let mut migrate_every: usize = 4;
    let mut seed: u64 = 42;
    let mut tune_block = false;
    let mut out_dir: Option<&str> = None;
    let mut top_k: usize = 6;
    let mut live_run = false;
    let mut live_top: usize = 8;
    let mut live_iters: u32 = 16;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--kernel" | "-k" => {
                i += 1;
                kernel_name = args.get(i).map(String::as_str);
            }
            "--case" | "-c" => {
                i += 1;
                case_path = args.get(i).map(String::as_str);
            }
            "--case-json" => {
                i += 1;
                case_inline = args.get(i).map(String::as_str);
            }
            "--g13" => g13_mode = true,
            "--ptx" => g13_mode = false,
            "--gens" => {
                i += 1;
                let Some(v) = args.get(i).and_then(|s| s.parse::<usize>().ok()) else {
                    println!("{}", err_json("args", "--gens expects an integer"));
                    return ExitCode::FAILURE;
                };
                gens = v.clamp(1, 500);
            }
            "--pop" => {
                i += 1;
                let Some(v) = args.get(i).and_then(|s| s.parse::<usize>().ok()) else {
                    println!("{}", err_json("args", "--pop expects an integer"));
                    return ExitCode::FAILURE;
                };
                pop = v.clamp(2, 256);
            }
            "--islands" => {
                i += 1;
                let Some(v) = args.get(i).and_then(|s| s.parse::<usize>().ok()) else {
                    println!("{}", err_json("args", "--islands expects an integer"));
                    return ExitCode::FAILURE;
                };
                n_islands = v.clamp(1, 8);
            }
            "--migrate-every" => {
                i += 1;
                let Some(v) = args.get(i).and_then(|s| s.parse::<usize>().ok()) else {
                    println!("{}", err_json("args", "--migrate-every expects an integer"));
                    return ExitCode::FAILURE;
                };
                migrate_every = v.clamp(1, 100);
            }
            "--seed" => {
                i += 1;
                let Some(v) = args.get(i).and_then(|s| s.parse::<u64>().ok()) else {
                    println!("{}", err_json("args", "--seed expects a u64"));
                    return ExitCode::FAILURE;
                };
                seed = v;
            }
            "--tune-block" => tune_block = true,
            "--out-dir" => {
                i += 1;
                out_dir = args.get(i).map(String::as_str);
            }
            "--top" => {
                i += 1;
                let Some(v) = args.get(i).and_then(|s| s.parse::<usize>().ok()) else {
                    println!("{}", err_json("args", "--top expects an integer"));
                    return ExitCode::FAILURE;
                };
                top_k = v.clamp(1, 32);
            }
            "--live" => live_run = true,
            "--live-top" => {
                i += 1;
                let Some(v) = args.get(i).and_then(|s| s.parse::<usize>().ok()) else {
                    println!("{}", err_json("args", "--live-top expects an integer"));
                    return ExitCode::FAILURE;
                };
                live_top = v.clamp(1, MAX_LIVE_BATCH_KERNELS);
            }
            "--iters" => {
                i += 1;
                let Some(v) = args.get(i).and_then(|s| s.parse::<u32>().ok()) else {
                    println!("{}", err_json("args", "--iters expects an integer"));
                    return ExitCode::FAILURE;
                };
                live_iters = v;
            }
            other if source.is_none() && (!other.starts_with('-') || other == "-") => {
                source = Some(other);
            }
            other => {
                println!("{}", err_json("args", &format!("unknown flag `{other}`")));
                return ExitCode::FAILURE;
            }
        }
        i += 1;
    }

    let Some(src_arg) = source else {
        println!(
            "{}",
            err_json(
                "args",
                "usage: fabimacptx evolve <seed.kir|ptx|dir|-> --case <f>|--case-json <j> [--gens N] [--pop P] [--seed S] [--g13|--ptx] [--tune-block] [--out-dir <dir>] [--top K] [--live] [--live-top L] [--iters I]"
            )
        );
        return ExitCode::FAILURE;
    };

    let case = match load_case_opt(case_path, case_inline) {
        Ok(Some(c)) => c,
        Ok(None) => {
            println!(
                "{}",
                err_json("args", "evolve requires --case or --case-json")
            );
            return ExitCode::FAILURE;
        }
        Err(e) => {
            println!("{}", err_json("case", &e));
            return ExitCode::FAILURE;
        }
    };

    let seeds = match load_seed_modules(src_arg, kernel_name) {
        Ok(s) => s,
        Err(e) => {
            println!("{}", err_json("seed", &e));
            return ExitCode::FAILURE;
        }
    };

    let mode = if g13_mode {
        FloatMode::G13
    } else {
        FloatMode::Ptx
    };
    let t_start = Instant::now();
    let mut rng = Rng::new(seed);

    // 1. Evaluate baseline (first seed with default `-O2` OptTune) and capture reference output
    //    so every evolved candidate is verified against baseline even when `--case` omits `check`.
    let (base_id, base_mod, base_kidx) = &seeds[0];
    let baseline = match evaluate_genome(
        Genome {
            module: base_mod.clone(),
            kernel_name: base_mod.kernels[*base_kidx].name.clone(),
            tune: OptTune::default(),
            block_x: None,
            lineage: format!("base:{base_id}"),
        },
        &case,
        mode,
        None,
        tune_block,
        live_run,
    ) {
        Ok(e) => e,
        Err(stage) => {
            println!(
                "{}",
                err_json(stage, "baseline seed failed verification/eval/codegen")
            );
            return ExitCode::FAILURE;
        }
    };
    let baseline_ref_global = baseline.cpu_global.clone();

    let mut islands: Vec<IslandArchive> = (0..n_islands).map(|_| IslandArchive::new()).collect();
    let mut bandit = Ucb1Bandit::new(tune_block);
    let mut unique_hashes: BTreeSet<u64> = BTreeSet::new();
    let mut total_evals: usize = 1;
    let mut valid_evals: usize = 1;
    let mut migrations: usize = 0;
    let mut fail_hist: BTreeMap<&'static str, usize> = BTreeMap::new();

    unique_hashes.insert(baseline.metrics.code_hash);
    let baseline_summary = (
        baseline.metrics.code_hash,
        baseline.metrics.si_bytes,
        baseline.metrics.gprs,
        baseline.metrics.occ.occ_pct,
        baseline.metrics.est_cycles,
        baseline.metrics.stall_cycles,
        baseline.metrics.mix.wait,
    );

    // Preserve a copy of baseline for live comparison before seeding islands.
    let baseline_for_live = if live_run {
        Some((
            baseline.metrics.code_hash,
            baseline.metrics.silicon.clone(),
            baseline.grid,
            baseline.block,
            baseline.uniform_template.clone(),
            baseline.cpu_global.clone(),
        ))
    } else {
        None
    };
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
    for (si, (id, m, kidx)) in seeds.iter().enumerate() {
        let kname = m.kernels[*kidx].name.clone();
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

    let eval_batch_parallel = |batch: Vec<(Genome, usize, Option<usize>)>| -> Vec<(
        usize,
        Option<usize>,
        Result<EvaluatedElite, &'static str>,
    )> {
        let n = batch.len();
        if n == 0 {
            return Vec::new();
        }
        let threads = thread::available_parallelism()
            .map(std::num::NonZeroUsize::get)
            .unwrap_or(1)
            .min(n);
        let chunk_sz = n.div_ceil(threads);
        let mut results = Vec::with_capacity(n);
        thread::scope(|s| {
            let mut handles = Vec::with_capacity(threads);
            let base_ref = baseline_ref_global.as_deref();
            for chunk in batch.chunks(chunk_sz) {
                let case_ref = &case;
                handles.push(s.spawn(move || {
                    chunk
                        .iter()
                        .map(|(g, isl_idx, arm_idx)| {
                            (
                                *isl_idx,
                                *arm_idx,
                                evaluate_genome(
                                    g.clone(),
                                    case_ref,
                                    mode,
                                    base_ref,
                                    tune_block,
                                    live_run,
                                ),
                            )
                        })
                        .collect::<Vec<_>>()
                }));
            }
            for h in handles {
                if let Ok(part) = h.join() {
                    results.extend(part);
                }
            }
        });
        results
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
        eval_batch_parallel(gen0),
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
            let Some(pa) = islands[isl_idx].cells.get(&pa_key).cloned() else {
                continue;
            };
            let base_child = if islands[isl_idx].cells.len() >= 2 && rng.gen_range(10) < 3 {
                match islands[isl_idx]
                    .sample_novelty_weighted(&mut rng)
                    .and_then(|k| islands[isl_idx].cells.get(&k))
                {
                    Some(pb) => crossover_genomes(&pa.genome, &pb.genome, &mut rng),
                    None => pa.genome.clone(),
                }
            } else {
                pa.genome.clone()
            };
            let arm_idx = bandit.select(&mut rng);
            let mutated = mutate_genome_with_arm(&base_child, bandit.arm(arm_idx), &mut rng);
            offspring.push((mutated, isl_idx, Some(arm_idx)));
        }
        ingest(
            eval_batch_parallel(offspring),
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

    // 5. Optional gated live Apple Silicon promotion of top unique elites (+ baseline for A/B).
    let mut live_meta = String::new();
    if live_run && !elites.is_empty() {
        let mut live_inputs: Vec<LiveKernelInput> = Vec::new();
        let mut elite_indices: Vec<usize> = Vec::new();
        let max_elites = live_top.min(MAX_LIVE_BATCH_KERNELS);
        let mut base_in_elites: Option<usize> = None;

        for (idx, e) in elites.iter().enumerate().take(max_elites) {
            if e.metrics.code_hash == baseline_summary.0 && e.block[0] == case.launch.block[0] {
                base_in_elites = Some(live_inputs.len());
            }
            if let Some((ref tmpl, ref rebase)) = e.uniform_template {
                live_inputs.push(LiveKernelInput {
                    id: format!("e{}", idx + 1),
                    binary: e.metrics.silicon.clone(),
                    grid: e.grid,
                    block: e.block,
                    uniform_template: tmpl.clone(),
                    rebase_offsets: rebase.clone(),
                });
                elite_indices.push(idx);
            }
        }

        // Append baseline at the end if not already in the top-K so live A/B speedup is exact.
        let mut extra_base_slot: Option<usize> = None;
        if base_in_elites.is_none()
            && live_inputs.len() < MAX_LIVE_BATCH_KERNELS
            && let Some((_, ref b_si, b_grid, b_blk, Some((ref b_tmpl, ref b_rebase)), _)) =
                baseline_for_live
        {
            extra_base_slot = Some(live_inputs.len());
            live_inputs.push(LiveKernelInput {
                id: "baseline_o2".to_owned(),
                binary: b_si.clone(),
                grid: b_grid,
                block: b_blk,
                uniform_template: b_tmpl.clone(),
                rebase_offsets: b_rebase.clone(),
            });
        }

        let report = match run_live_kir_batch(&case.global_init, &live_inputs, live_iters) {
            Ok(r) => r,
            Err(e) => {
                println!("{}", err_json("live", &e.to_string()));
                return ExitCode::FAILURE;
            }
        };

        let mut base_p50_ns: Option<u64> = None;
        let mut live_passed: usize = 0;
        let mut live_failed: usize = 0;
        for (slot, res) in report.results.iter().enumerate() {
            if Some(slot) == extra_base_slot {
                let b_cpu_ref = baseline_for_live
                    .as_ref()
                    .and_then(|(_, _, _, _, _, cpu)| cpu.as_deref());
                let chk = match verify_output_against_case(&case, &res.output_global, b_cpu_ref) {
                    Ok(r) => r,
                    Err(e) => {
                        println!("{}", err_json("live_check", &e));
                        return ExitCode::FAILURE;
                    }
                };
                if res.guards_ok && chk.ok {
                    base_p50_ns = Some(res.gpu_p50_ns);
                }
                continue;
            }
            let eidx = elite_indices[slot];
            let eff_case = effective_case_for_block(&case, elites[eidx].genome.block_x);
            let chk = match verify_output_against_case(
                &eff_case,
                &res.output_global,
                elites[eidx].cpu_global.as_deref(),
            ) {
                Ok(r) => r,
                Err(e) => {
                    println!("{}", err_json("live_check", &e));
                    return ExitCode::FAILURE;
                }
            };
            let ok = res.guards_ok && chk.ok;
            if ok {
                live_passed += 1;
                if Some(slot) == base_in_elites {
                    base_p50_ns = Some(res.gpu_p50_ns);
                }
                elites[eidx].status = ValidationStatus::HardwareVerified;
                elites[eidx].live = Some(LiveResult {
                    ok: true,
                    guards: res.guards_ok,
                    live_ulp: chk.max_ulp,
                    mismatches: chk.mismatches,
                    min_ns: res.gpu_min_ns,
                    p50_ns: res.gpu_p50_ns,
                    p90_ns: res.gpu_p90_ns,
                    wall_us: res.wall_med_us,
                });
            } else {
                live_failed += 1;
                *fail_hist.entry("live_verify").or_insert(0) += 1;
                elites[eidx].status = ValidationStatus::Rejected;
                elites[eidx].live = None;
            }
        }

        // Explicitly exclude all rejected live candidates from ranking, speedup, and export.
        // If every live-tested elite failed verification, fail immediately rather than letting
        // untested elites mask the failure.
        elites.retain(|e| e.status != ValidationStatus::Rejected);
        if live_passed == 0 || elites.is_empty() {
            println!(
                "{}",
                err_json("live_verify", "all live-tested elites failed verification")
            );
            return ExitCode::FAILURE;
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

        let rc_delta = report
            .post_recovery_count
            .saturating_sub(report.pre_recovery_count);
        let best_p50_ns = elites
            .first()
            .filter(|e| e.status == ValidationStatus::HardwareVerified)
            .and_then(|e| e.live.as_ref().map(|l| l.p50_ns))
            .unwrap_or(0);
        let base_ns_field = match base_p50_ns {
            Some(b) if best_p50_ns > 0 => {
                let speedup = (b as f64) / (best_p50_ns as f64);
                format!(
                    ",\"base_p50_ns\":{b},\"best_p50_ns\":{best_p50_ns},\"speedup\":{speedup:.3}"
                )
            }
            Some(b) => format!(",\"base_p50_ns\":{b}"),
            None => String::new(),
        };
        let _ = write!(
            live_meta,
            ",\"live\":{{\"dev\":{},\"tested\":{},\"passed\":{live_passed},\"failed\":{live_failed},\"iters\":{},\"rc_delta\":{rc_delta}{base_ns_field}}}",
            escape(&report.device_name),
            report.results.len(),
            report.timed_iters
        );
    }

    // 6. Optional export of top elites to `--out-dir` for outer-LLM inspection.
    if let Some(dir) = out_dir {
        if let Err(e) = fs::create_dir_all(dir) {
            println!("{}", err_json("write", &format!("create `{dir}`: {e}")));
            return ExitCode::FAILURE;
        }
        let mut manifest = String::from("[");
        for (idx, e) in elites.iter().take(top_k).enumerate() {
            let fname = format!("elite_{:02}.kir", idx + 1);
            let fpath = Path::new(dir).join(&fname);
            if let Err(err) = fs::write(&fpath, e.genome.module.to_string()) {
                println!(
                    "{}",
                    err_json("write", &format!("write `{}`: {err}", fpath.display()))
                );
                return ExitCode::FAILURE;
            }
            if idx > 0 {
                manifest.push(',');
            }
            manifest.push_str(&format_elite_json(e, &fname));
        }
        manifest.push(']');
        let mpath = Path::new(dir).join("elites.json");
        if let Err(err) = fs::write(&mpath, manifest) {
            println!(
                "{}",
                err_json("write", &format!("write `{}`: {err}", mpath.display()))
            );
            return ExitCode::FAILURE;
        }
    }

    let elapsed_ms = t_start.elapsed().as_millis() as u64;
    let evals_per_sec = if elapsed_ms > 0 {
        (total_evals as f64) * 1000.0 / (elapsed_ms as f64)
    } else {
        total_evals as f64
    };

    let Some(best) = elites.first() else {
        println!("{}", err_json("evolve", "archive empty"));
        return ExitCode::FAILURE;
    };
    let d_si = best.metrics.si_bytes as isize - baseline_summary.1 as isize;
    let d_gprs = i32::from(best.metrics.gprs) - i32::from(baseline_summary.2);
    let d_cyc = best.metrics.est_cycles as i64 - baseline_summary.4 as i64;
    let d_stall = best.metrics.stall_cycles as i64 - baseline_summary.5 as i64;
    let d_wait = best.metrics.mix.wait as isize - baseline_summary.6 as isize;

    let mut out = format!(
        "{{\"ok\":true,\"gens\":{gens},\"pop\":{pop},\"islands\":{n_islands},\"migrations\":{migrations},\"seed\":{seed},\"evals\":{total_evals},\"valid\":{valid_evals},\"unique\":{},\"niches\":{},\"ms\":{elapsed_ms},\"evals_s\":{evals_per_sec:.1}{live_meta},\"baseline\":{{\"hash\":\"{:016x}\",\"si_b\":{},\"gprs\":{},\"occ_pct\":{},\"est_cyc\":{},\"stall_cyc\":{},\"wait\":{}}},\"delta\":{{\"si_b\":{d_si},\"gprs\":{d_gprs},\"est_cyc\":{d_cyc},\"stall_cyc\":{d_stall},\"wait\":{d_wait}}},\"bandit_top\":[",
        unique_hashes.len(),
        elites.len(),
        baseline_summary.0,
        baseline_summary.1,
        baseline_summary.2,
        baseline_summary.3,
        baseline_summary.4,
        baseline_summary.5,
        baseline_summary.6,
    );
    for (idx, (arm, pulls, avg)) in bandit.top_arms(5).into_iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        let _ = write!(
            out,
            "{{\"arm\":{},\"pulls\":{pulls},\"avg\":{avg:.2}}}",
            escape(arm)
        );
    }
    out.push_str("],\"fails\":{");
    for (idx, (stage, cnt)) in fail_hist.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        let _ = write!(out, "{}:{cnt}", escape(stage));
    }
    out.push_str("},\"elites\":[");
    for (idx, e) in elites.iter().take(top_k).enumerate() {
        if idx > 0 {
            out.push(',');
        }
        let eid = format!("e{}", idx + 1);
        out.push_str(&format_elite_json(e, &eid));
    }
    out.push_str("]}");
    println!("{out}");
    ExitCode::SUCCESS
}
