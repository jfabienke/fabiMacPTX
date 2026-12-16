// SPDX-License-Identifier: MIT OR Apache-2.0
//! Persistent, single-writer MAP-Elites archive. Each round checks the original
//! case, arithmetic mode and CPU baseline before evaluating new candidates.
use crate::{batch::CandidateInput, mutate::Rng, parallel_map};
use agx_codegen::{OptLevel, fnv1a64};
use kir::ir::Module;
use kir_eval::{
    CaseSpec, CompileMetrics, Compiler, EvalError, FloatMode, evaluate,
    json::{self, Val, escape},
    load_case,
};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};

const MAX_INSIGHTS: usize = 16;
const STAGNATION_THRESHOLD: u64 = 3;

#[derive(Clone, Debug)]
pub struct ArchiveEntry {
    pub id: String,
    pub hash: String,
    pub island: usize,
    pub niche: [u8; 3],
    pub thought: String,
    pub si_b: usize,
    pub gprs: u8,
    pub occ_pct: u8,
    pub occ_lim: String,
    pub est_cyc: u64,
    pub stall_cyc: u64,
    pub wait: usize,
    pub visits: u64,
    pub p50_ns: Option<u64>,
}

impl ArchiveEntry {
    fn rank_key(&self) -> (u8, u64, u64, u8, usize) {
        match self.p50_ns {
            Some(ns) => (0, ns, self.est_cyc, self.gprs, self.si_b),
            None => (1, self.est_cyc, self.stall_cyc, self.gprs, self.si_b),
        }
    }

    pub fn to_json(&self, archive_dir: Option<&Path>) -> String {
        let mut s = format!(
            "{{\"id\":{},\"hash\":{},\"island\":{},\"niche\":[{},{},{}],\"thought\":{},\"si_b\":{},\"gprs\":{},\"occ_pct\":{},\"occ_lim\":{},\"est_cyc\":{},\"stall_cyc\":{},\"wait\":{},\"visits\":{}",
            escape(&self.id),
            escape(&self.hash),
            self.island,
            self.niche[0],
            self.niche[1],
            self.niche[2],
            escape(&self.thought),
            self.si_b,
            self.gprs,
            self.occ_pct,
            escape(&self.occ_lim),
            self.est_cyc,
            self.stall_cyc,
            self.wait,
            self.visits
        );
        if let Some(ns) = self.p50_ns {
            let _ = write!(s, ",\"p50_ns\":{ns}");
        }
        if let Some(dir) = archive_dir {
            let kpath = dir.join("elites").join(format!("{}.kir", self.hash));
            let _ = write!(s, ",\"kir\":{}", escape(&kpath.to_string_lossy()));
        }
        s.push('}');
        s
    }

    fn from_val(v: &Val) -> Result<Self, String> {
        let obj = v.as_obj()?;
        let get_str = |k: &str| -> Result<String, String> {
            obj.get(k)
                .ok_or_else(|| format!("missing `{k}`"))?
                .as_str()
                .map(str::to_owned)
        };
        let get_u64 = |k: &str| -> Result<u64, String> {
            obj.get(k).ok_or_else(|| format!("missing `{k}`"))?.as_u64()
        };
        let niche_arr = obj
            .get("niche")
            .ok_or_else(|| "missing `niche`".to_owned())?
            .as_arr()?;
        if niche_arr.len() != 3 {
            return Err("niche must have 3 items".to_owned());
        }
        let niche = [
            niche_arr[0].as_u64()? as u8,
            niche_arr[1].as_u64()? as u8,
            niche_arr[2].as_u64()? as u8,
        ];
        let p50_ns = match obj.get("p50_ns") {
            Some(pv) => Some(pv.as_u64()?),
            None => None,
        };
        Ok(Self {
            id: get_str("id")?,
            hash: get_str("hash")?,
            island: get_u64("island")? as usize,
            niche,
            thought: obj
                .get("thought")
                .and_then(|t| t.as_str().ok())
                .unwrap_or("")
                .to_owned(),
            si_b: get_u64("si_b")? as usize,
            gprs: get_u64("gprs")? as u8,
            occ_pct: get_u64("occ_pct")? as u8,
            occ_lim: obj
                .get("occ_lim")
                .and_then(|t| t.as_str().ok())
                .unwrap_or("none")
                .to_owned(),
            est_cyc: get_u64("est_cyc")?,
            stall_cyc: get_u64("stall_cyc")?,
            wait: get_u64("wait")? as usize,
            visits: obj.get("visits").and_then(|t| t.as_u64().ok()).unwrap_or(0),
            p50_ns,
        })
    }
}

#[derive(Debug)]
pub struct ArchiveState {
    pub islands: usize,
    pub round: u64,
    pub stagnant: Vec<u64>,
    pub elites: Vec<ArchiveEntry>,
}

impl ArchiveState {
    fn save(&self, dir: &Path) -> Result<(), String> {
        let mut s = format!(
            "{{\"islands\":{},\"round\":{},\"stagnant\":[",
            self.islands, self.round
        );
        for (i, &st) in self.stagnant.iter().enumerate() {
            if i > 0 {
                s.push(',');
            }
            let _ = write!(s, "{st}");
        }
        s.push_str("],\"elites\":[");
        for (i, e) in self.elites.iter().enumerate() {
            if i > 0 {
                s.push(',');
            }
            s.push_str(&e.to_json(None));
        }
        s.push_str("]}");
        fs::write(dir.join("state.json"), s).map_err(|e| format!("write state.json: {e}"))
    }

    pub fn load(dir: &Path) -> Result<Self, String> {
        let text = fs::read_to_string(dir.join("state.json"))
            .map_err(|e| format!("read state.json: {e}"))?;
        let val = json::parse(&text)?;
        let obj = val.as_obj()?;
        let islands = (obj
            .get("islands")
            .ok_or_else(|| "missing `islands`".to_owned())?
            .as_u64()? as usize)
            .clamp(1, 8);
        let round = obj
            .get("round")
            .ok_or_else(|| "missing `round`".to_owned())?
            .as_u64()?;
        let mut stagnant = Vec::with_capacity(islands);
        if let Some(sv) = obj.get("stagnant") {
            for item in sv.as_arr()? {
                stagnant.push(item.as_u64()?);
            }
        }
        stagnant.resize(islands, 0);

        let mut elites = Vec::new();
        if let Some(ev) = obj.get("elites") {
            for item in ev.as_arr()? {
                let entry = ArchiveEntry::from_val(item)?;
                if entry.island >= islands {
                    return Err("elite island outside archive".into());
                }
                elites.push(entry);
            }
        }
        Ok(Self {
            islands,
            round,
            stagnant,
            elites,
        })
    }

    fn insert_elite(&mut self, entry: ArchiveEntry) -> bool {
        if let Some(pos) = self
            .elites
            .iter()
            .position(|e| e.island == entry.island && e.niche == entry.niche)
        {
            if entry.rank_key() < self.elites[pos].rank_key() {
                self.elites[pos] = entry;
                return true;
            }
            return false;
        }
        self.elites.push(entry);
        true
    }

    fn has_hash_in_island(&self, island: usize, hash: &str) -> bool {
        self.elites
            .iter()
            .any(|e| e.island == island && e.hash == hash)
    }

    pub fn best_overall(&self) -> Option<&ArchiveEntry> {
        self.elites.iter().min_by_key(|e| e.rank_key())
    }
}

fn case_contract_hash(case: &CaseSpec, mode_label: &str) -> String {
    let mut buf = Vec::with_capacity(case.initial_memory().len() + case.source().len() + 64);
    buf.extend_from_slice(mode_label.as_bytes());
    buf.push(0);
    for d in case.launch().grid {
        buf.extend_from_slice(&d.to_le_bytes());
    }
    for d in case.launch().block {
        buf.extend_from_slice(&d.to_le_bytes());
    }
    buf.extend_from_slice(&(case.launch().dynamic_shared as u64).to_le_bytes());
    buf.extend_from_slice(case.initial_memory());
    buf.push(0xff);
    buf.extend_from_slice(case.source().as_bytes());
    format!("{:016x}", fnv1a64(&buf))
}

struct ValidationContract {
    case_hash: String,
    baseline_out_hash: String,
    mode: String,
}

impl ValidationContract {
    fn save(&self, dir: &Path) -> Result<(), String> {
        let s = format!(
            "{{\"case_hash\":{},\"baseline_out_hash\":{},\"mode\":{}}}",
            escape(&self.case_hash),
            escape(&self.baseline_out_hash),
            escape(&self.mode)
        );
        fs::write(dir.join("validation.json"), s).map_err(|e| format!("write validation.json: {e}"))
    }

    fn load(dir: &Path) -> Result<Self, String> {
        let text = fs::read_to_string(dir.join("validation.json"))
            .map_err(|e| format!("read validation.json: {e}"))?;
        let val = json::parse(&text)?;
        let obj = val.as_obj()?;
        let case_hash = obj
            .get("case_hash")
            .ok_or_else(|| "missing `case_hash` in validation.json".to_owned())?
            .as_str()?
            .to_owned();
        let baseline_out_hash = obj
            .get("baseline_out_hash")
            .ok_or_else(|| "missing `baseline_out_hash` in validation.json".to_owned())?
            .as_str()?
            .to_owned();
        let mode = obj
            .get("mode")
            .ok_or_else(|| "missing `mode` in validation.json".to_owned())?
            .as_str()?
            .to_owned();
        Ok(Self {
            case_hash,
            baseline_out_hash,
            mode,
        })
    }
}

pub fn load_insights(dir: &Path) -> Result<Vec<String>, String> {
    let p = dir.join("insights.json");
    if !p.exists() {
        return Ok(Vec::new());
    }
    let text = fs::read_to_string(&p).map_err(|e| format!("read insights.json: {e}"))?;
    let val = json::parse(&text)?;
    let mut out = Vec::new();
    for item in val.as_arr()? {
        out.push(item.as_str()?.to_owned());
    }
    Ok(out)
}

fn save_insights(dir: &Path, insights: &[String]) -> Result<(), String> {
    let mut s = String::from("[");
    for (i, item) in insights.iter().enumerate() {
        if i > 0 {
            s.push(',');
        }
        s.push_str(&escape(item));
    }
    s.push(']');
    fs::write(dir.join("insights.json"), s).map_err(|e| format!("write insights.json: {e}"))
}

fn niche_of(m: &CompileMetrics) -> [u8; 3] {
    let key = crate::NicheKey::from_metrics(m, 0, false);
    [key.reg_grp, key.sh_bucket, key.wait_bucket]
}

fn entry_from_eval(
    id: String,
    thought: String,
    island: usize,
    m: &CompileMetrics,
    p50_ns: Option<u64>,
) -> ArchiveEntry {
    ArchiveEntry {
        id,
        hash: format!("{:016x}", m.code_hash),
        island,
        niche: niche_of(m),
        thought,
        si_b: m.si_bytes,
        gprs: m.gprs,
        occ_pct: m.occ.occ_pct,
        occ_lim: m.occ.limiter.to_owned(),
        est_cyc: m.est_cycles,
        stall_cyc: m.stall_cycles,
        wait: m.mix.wait,
        visits: 0,
        p50_ns,
    }
}

fn mode_label(mode: FloatMode) -> Result<&'static str, EvalError> {
    match mode {
        FloatMode::G13 => Ok("g13"),
        FloatMode::Ptx => Ok("ptx"),
        _ => Err(EvalError::new("case", "unknown archive arithmetic mode")),
    }
}

fn write_error(e: String) -> EvalError {
    EvalError::new("write", e)
}
fn archive_error(e: String) -> EvalError {
    EvalError::new("archive", e)
}

/// Establish an archive from an evaluated seed. Use a separate directory for each search.
pub fn initialize(
    dir: &Path,
    seed: &crate::Seed,
    case: &CaseSpec,
    mode: FloatMode,
    opt: OptLevel,
    islands: usize,
) -> Result<ArchiveEntry, EvalError> {
    if !(1..=8).contains(&islands) {
        return Err(EvalError::new("args", "expected 1..=8 islands"));
    }
    let label = mode_label(mode)?;
    let module = seed.module();
    let result = evaluate(module, Some(seed.entry()), case, mode, opt, None)?;
    let entry = entry_from_eval(
        seed.id().into(),
        "initial seed".to_owned(),
        0,
        &result.metrics,
        None,
    );
    fs::create_dir_all(dir.join("elites"))
        .map_err(|e| write_error(format!("create archive dir: {e}")))?;
    let kir_text = module.to_string();
    for (fname, bytes) in [
        ("baseline.kir", kir_text.as_bytes()),
        ("baseline.case.json", case.source().as_bytes()),
        ("baseline_out.bin", result.cpu.output.as_slice()),
    ] {
        fs::write(dir.join(fname), bytes)
            .map_err(|e| write_error(format!("write {fname}: {e}")))?;
    }
    ValidationContract {
        case_hash: case_contract_hash(case, label),
        baseline_out_hash: format!("{:016x}", fnv1a64(&result.cpu.output)),
        mode: label.into(),
    }
    .save(dir)
    .map_err(write_error)?;
    fs::write(
        dir.join("elites").join(format!("{}.kir", entry.hash)),
        kir_text,
    )
    .map_err(|e| write_error(format!("write seed kir: {e}")))?;
    ArchiveState {
        islands,
        round: 0,
        stagnant: vec![0; islands],
        elites: vec![entry.clone()],
    }
    .save(dir)
    .map_err(write_error)?;
    save_insights(dir, &[]).map_err(write_error)?;
    Ok(entry)
}

/// A validated snapshot for a single ingestion round.
pub struct Archive {
    dir: PathBuf,
    state: ArchiveState,
    case: CaseSpec,
    baseline: Vec<u8>,
    mode: FloatMode,
}

/// Candidate that passed the CPU and Tier-1 checks.
pub struct IngestEval {
    pub id: String,
    thought: String,
    module: std::sync::Arc<Module>,
    pub metrics: CompileMetrics,
    pub uniform_template: kir_eval::LaunchBindings,
    pub cpu_global: Vec<u8>,
}

/// Evaluated round awaiting optional timing results. Dropping it leaves the archive unchanged.
pub struct PendingRound {
    archive: Archive,
    target_island: usize,
    novel_valid: Vec<IngestEval>,
    planned: usize,
    rejected_dups: usize,
    fail_hist: BTreeMap<&'static str, usize>,
}

/// Result from a caller's measured run, in candidate order.
#[derive(Clone, Copy, Debug)]
pub enum Trial {
    Verified { p50_ns: u64 },
    Rejected,
}

pub struct IngestReport {
    pub state: ArchiveState,
    pub target_island: usize,
    pub accepted: usize,
    pub migrations: usize,
    pub rejected_dups: usize,
    pub fail_hist: BTreeMap<&'static str, usize>,
}

impl Archive {
    /// Load the saved case unless an explicit matching case was supplied.
    pub fn open(
        dir: &Path,
        mode: FloatMode,
        supplied: Option<CaseSpec>,
    ) -> Result<Self, EvalError> {
        let state = ArchiveState::load(dir).map_err(archive_error)?;
        let contract = ValidationContract::load(dir).map_err(archive_error)?;
        let label = mode_label(mode)?;
        if label != contract.mode {
            return Err(EvalError::new(
                "case",
                format!(
                    "float mode `{label}` does not match archive contract mode `{}`",
                    contract.mode
                ),
            ));
        }
        let (case, source) = if let Some(case) = supplied {
            (case, "supplied --case")
        } else {
            let raw = fs::read_to_string(dir.join("baseline.case.json"))
                .map_err(|e| archive_error(format!("read baseline.case.json: {e}")))?;
            (
                load_case(&raw).map_err(|e| EvalError::new("case", e))?,
                "archive baseline.case.json",
            )
        };
        if case_contract_hash(&case, label) != contract.case_hash {
            return Err(EvalError::new(
                "case",
                format!(
                    "{source} does not match immutable archive validation contract; restore baseline.case.json or init a new archive"
                ),
            ));
        }
        let baseline = fs::read(dir.join("baseline_out.bin"))
            .map_err(|e| archive_error(format!("read baseline_out.bin: {e}")))?;
        if format!("{:016x}", fnv1a64(&baseline)) != contract.baseline_out_hash {
            return Err(archive_error(
                "archive baseline_out.bin does not match immutable archive validation contract"
                    .into(),
            ));
        }
        Ok(Self {
            dir: dir.to_owned(),
            state,
            case,
            baseline,
            mode,
        })
    }

    pub fn state(&self) -> &ArchiveState {
        &self.state
    }

    /// Run one offline round and persist its accepted elites.
    pub fn ingest(
        self,
        candidates: Vec<CandidateInput>,
        kernel_name: Option<&str>,
        opt: OptLevel,
        island: Option<usize>,
    ) -> Result<IngestReport, EvalError> {
        self.prepare(candidates, kernel_name, opt, island, 0)?
            .finish(&[])
    }

    /// Evaluate candidates and reserve the first `measure` unique slots for timing.
    pub fn prepare(
        self,
        candidates: Vec<CandidateInput>,
        kernel_name: Option<&str>,
        opt: OptLevel,
        island: Option<usize>,
        measure: usize,
    ) -> Result<PendingRound, EvalError> {
        if candidates.is_empty() {
            return Err(archive_error("no candidates to ingest".into()));
        }
        let state = &self.state;
        let target_island = island.unwrap_or(state.round as usize) % state.islands;
        let compiler = Compiler::default();
        let outcomes = parallel_map(candidates, |cand| -> Result<IngestEval, &'static str> {
            let src = cand.src.map_err(|(stage, _)| stage)?;
            let module = compiler.parse(&src).map_err(|e| e.stage)?;
            let result = compiler
                .evaluate(
                    &module,
                    kernel_name,
                    &self.case,
                    self.mode,
                    opt,
                    Some(&self.baseline),
                )
                .map_err(|e| e.stage)?;
            Ok(IngestEval {
                id: cand.id,
                thought: cand.thought,
                module,
                metrics: result.metrics,
                uniform_template: result.uniforms,
                cpu_global: if measure == 0 {
                    Vec::new()
                } else {
                    result.cpu.output
                },
            })
        })?;
        let mut fail_hist: BTreeMap<&'static str, usize> = BTreeMap::new();
        let mut rejected_dups = 0usize;
        let mut seen_batch: BTreeSet<String> = BTreeSet::new();
        let mut novel_valid: Vec<IngestEval> = Vec::new();

        for res in outcomes {
            match res {
                Ok(ev) => {
                    let h = format!("{:016x}", ev.metrics.code_hash);
                    if (measure == 0 && state.has_hash_in_island(target_island, &h))
                        || !seen_batch.insert(h)
                    {
                        rejected_dups += 1;
                        continue;
                    }
                    novel_valid.push(ev);
                }
                Err(stage) => {
                    *fail_hist.entry(stage).or_insert(0) += 1;
                }
            }
        }

        let planned = measure.min(novel_valid.len());
        Ok(PendingRound {
            archive: self,
            target_island,
            novel_valid,
            planned,
            rejected_dups,
            fail_hist,
        })
    }
}

impl PendingRound {
    pub fn case(&self) -> &CaseSpec {
        &self.archive.case
    }
    pub fn candidates_to_measure(&self) -> &[IngestEval] {
        &self.novel_valid[..self.planned]
    }

    /// Require one verdict per planned slot. Failed trials never enter the archive.
    pub fn finish(self, trials: &[Trial]) -> Result<IngestReport, EvalError> {
        if trials.len() != self.planned {
            return Err(EvalError::new(
                "live_verify",
                "incomplete or excess archive measurements",
            ));
        }
        let Self {
            archive,
            target_island,
            novel_valid,
            rejected_dups,
            mut fail_hist,
            ..
        } = self;
        let mut state = archive.state;
        let archive_dir = &archive.dir;
        let mut accepted = 0;
        for (idx, ev) in novel_valid.into_iter().enumerate() {
            let timing = match trials.get(idx) {
                Some(Trial::Rejected) => {
                    *fail_hist.entry("live_verify").or_insert(0) += 1;
                    continue;
                }
                Some(Trial::Verified { p50_ns }) => Some(*p50_ns),
                None => None,
            };
            let entry = entry_from_eval(ev.id, ev.thought, target_island, &ev.metrics, timing);
            let kir_path = archive_dir
                .join("elites")
                .join(format!("{}.kir", entry.hash));
            if state.insert_elite(entry) {
                accepted += 1;

                fs::write(kir_path, ev.module.to_string())
                    .map_err(|e| write_error(format!("write elite kir: {e}")))?;
            }
        }
        state.round += 1;
        if accepted > 0 {
            state.stagnant[target_island] = 0;
        } else {
            state.stagnant[target_island] += 1;
        }

        // Ring migration every 3 rounds across islands.
        let mut migrations = 0usize;
        if state.islands > 1 && state.round.is_multiple_of(3) {
            let mut best_per_island: Vec<Option<ArchiveEntry>> = vec![None; state.islands];
            for e in &state.elites {
                let slot = &mut best_per_island[e.island];
                let better = match slot {
                    None => true,
                    Some(cur) => e.rank_key() < cur.rank_key(),
                };
                if better {
                    *slot = Some(e.clone());
                }
            }
            for (src_i, maybe_e) in best_per_island.into_iter().enumerate() {
                if let Some(mut migrant) = maybe_e {
                    let dst_i = (src_i + 1) % state.islands;
                    migrant.island = dst_i;
                    migrant.visits = 0;
                    if state.insert_elite(migrant) {
                        migrations += 1;
                    }
                }
            }
        }

        state.save(archive_dir).map_err(write_error)?;
        Ok(IngestReport {
            state,
            target_island,
            accepted,
            migrations,
            rejected_dups,
            fail_hist,
        })
    }
}

pub struct Sample {
    pub round: u64,
    pub target_island: usize,
    pub stagnant_rounds: u64,
    pub stagnated: bool,
    pub parent: ArchiveEntry,
    pub inspirations: Vec<ArchiveEntry>,
    pub contrast: Option<(ArchiveEntry, ArchiveEntry)>,
    pub insights: Vec<String>,
}

/// Select a parent, record its visit and return diverse examples for the next round.
pub fn sample(
    archive_dir: &Path,
    island_opt: Option<usize>,
    n_insp: usize,
    seed_opt: Option<u64>,
) -> Result<Sample, EvalError> {
    let mut state = ArchiveState::load(archive_dir).map_err(archive_error)?;
    if state.elites.is_empty() {
        return Err(archive_error("archive has no elites".into()));
    }
    let insights = load_insights(archive_dir).map_err(archive_error)?;
    let target_island =
        island_opt.unwrap_or((state.round as usize) % state.islands) % state.islands;
    let stagnant_rounds = state.stagnant.get(target_island).copied().unwrap_or(0);
    let stagnated = stagnant_rounds >= STAGNATION_THRESHOLD;
    // Novelty-weighted parent selection from target island (fallback to global pool if empty).
    let mut pool_indices: Vec<usize> = state
        .elites
        .iter()
        .enumerate()
        .filter_map(|(idx, e)| (e.island == target_island).then_some(idx))
        .collect();
    if pool_indices.is_empty() {
        pool_indices = (0..state.elites.len()).collect();
    }

    let mut rng = Rng::new(seed_opt.unwrap_or(state.round.wrapping_mul(0x9e37_79b9) ^ 0x51a7));
    let total_w: f64 = pool_indices
        .iter()
        .map(|&idx| 1.0 / (1.0 + (state.elites[idx].visits as f64)))
        .sum();
    let mut pick = rng.gen_f64() * total_w;
    let mut parent_idx = pool_indices[0];
    for &idx in &pool_indices {
        let w = 1.0 / (1.0 + (state.elites[idx].visits as f64));
        if pick <= w {
            parent_idx = idx;
            break;
        }
        pick -= w;
    }
    state.elites[parent_idx].visits += 1;
    let parent = state.elites[parent_idx].clone();
    state.save(archive_dir).map_err(write_error)?;

    // Cross-niche / cross-island inspirations (AlphaEvolve).
    let mut cand_insp: Vec<&ArchiveEntry> = state
        .elites
        .iter()
        .filter(|e| e.hash != parent.hash)
        .collect();
    cand_insp.sort_by_key(|e| {
        let diff_niche = u8::from(e.niche == parent.niche);
        let diff_island = u8::from(e.island == parent.island);
        (diff_niche, diff_island, e.rank_key())
    });
    let mut inspirations: Vec<&ArchiveEntry> = Vec::new();
    let mut seen_h: BTreeSet<&str> = BTreeSet::new();
    seen_h.insert(&parent.hash);
    for e in cand_insp {
        if inspirations.len() >= n_insp {
            break;
        }
        if seen_h.insert(&e.hash) {
            inspirations.push(e);
        }
    }

    // Contrastive winner-vs-loser pair for ReEvo verbal-gradient reflection.
    let mut ranked: Vec<&ArchiveEntry> = state.elites.iter().collect();
    ranked.sort_by_key(|e| e.rank_key());

    let contrast = ranked
        .first()
        .zip(ranked.last())
        .filter(|(a, b)| a.hash != b.hash)
        .map(|(&a, &b)| (a.clone(), b.clone()));
    Ok(Sample {
        round: state.round,
        target_island,
        stagnant_rounds,
        stagnated,
        parent,
        inspirations: inspirations.into_iter().cloned().collect(),
        contrast,
        insights,
    })
}

pub fn add_insight(archive_dir: &Path, text: &str) -> Result<usize, EvalError> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Err(EvalError::new("args", "insight text must be non-empty"));
    }
    let mut insights = load_insights(archive_dir).map_err(archive_error)?;
    if !insights.iter().any(|s| s == trimmed) {
        insights.push(trimmed.to_owned());
        if insights.len() > MAX_INSIGHTS {
            let drop_n = insights.len() - MAX_INSIGHTS;
            insights.drain(0..drop_n);
        }
    }

    save_insights(archive_dir, &insights).map_err(write_error)?;
    Ok(insights.len())
}
