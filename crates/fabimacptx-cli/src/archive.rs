// SPDX-License-Identifier: MIT OR Apache-2.0
//! Zero-dependency persistent multi-island MAP-Elites archive (`fabimacptx archive`) combining:
//! - AlphaEvolve: multi-island archive, cross-niche inspirations, targeted KIR diffs
//! - ShinkaEvolve: novelty-weighted sampling, hash novelty rejection, running insight scratchpad
//! - ReEvo / EoH: `thought`+code pairs and contrastive winner-vs-loser verbal-gradient packets
//! - CodeEvolve / Promptbreeder: per-island stagnation tracking (`"mode":"refine"|"explore"`)

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::fs;
use std::path::Path;
use std::process::ExitCode;
use std::thread;

use agx_codegen::{OptLevel, fnv1a64};
use agx_iogpu::transport::{LiveKernelInput, MAX_LIVE_BATCH_KERNELS, run_live_kir_batch};
use kir::interp::FloatMode;

use crate::batch::{CandidateInput, load_candidates_with_resolver};
use crate::case::{CaseSpec, load_case, pack_uniform_template_for_live};
use crate::json::{self, Val, escape};
use crate::mutate::Rng;
use crate::{
    CompileMetrics, case_tg_threads, compile_for_g13, err_json, load_case_opt, parse_module_auto,
    read_input, run_agx_sim_differential, run_cpu_case, select_kernel, verify_output_against_case,
};

const MAX_INSIGHTS: usize = 16;
const STAGNATION_THRESHOLD: u64 = 3;

#[derive(Clone, Debug)]
struct ArchiveEntry {
    id: String,
    hash: String,
    island: usize,
    niche: [u8; 3],
    thought: String,
    si_b: usize,
    gprs: u8,
    occ_pct: u8,
    occ_lim: String,
    est_cyc: u64,
    stall_cyc: u64,
    wait: usize,
    visits: u64,
    p50_ns: Option<u64>,
}

impl ArchiveEntry {
    fn rank_key(&self) -> (u8, u64, u64, u8, usize) {
        match self.p50_ns {
            Some(ns) => (0, ns, self.est_cyc, self.gprs, self.si_b),
            None => (1, self.est_cyc, self.stall_cyc, self.gprs, self.si_b),
        }
    }

    fn to_json(&self, archive_dir: Option<&Path>) -> String {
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

struct ArchiveState {
    islands: usize,
    round: u64,
    stagnant: Vec<u64>,
    elites: Vec<ArchiveEntry>,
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

    fn load(dir: &Path) -> Result<Self, String> {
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
                elites.push(ArchiveEntry::from_val(item)?);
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

    fn best_overall(&self) -> Option<&ArchiveEntry> {
        self.elites.iter().min_by_key(|e| e.rank_key())
    }
}

fn case_contract_hash(case: &CaseSpec, mode_label: &str) -> String {
    let mut buf = Vec::with_capacity(case.global_init.len() + case.raw_json.len() + 64);
    buf.extend_from_slice(mode_label.as_bytes());
    buf.push(0);
    for d in case.launch.grid {
        buf.extend_from_slice(&d.to_le_bytes());
    }
    for d in case.launch.block {
        buf.extend_from_slice(&d.to_le_bytes());
    }
    buf.extend_from_slice(&(case.launch.dynamic_shared as u64).to_le_bytes());
    buf.extend_from_slice(&case.global_init);
    buf.push(0xff);
    buf.extend_from_slice(case.raw_json.as_bytes());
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

fn load_insights(dir: &Path) -> Result<Vec<String>, String> {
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
    [m.occ.reg_groups, sh_bucket, wait_bucket]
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

fn cmd_archive_init(args: &[String]) -> ExitCode {
    let mut dir: Option<&str> = None;
    let mut seed_path: Option<&str> = None;
    let mut case_path: Option<&str> = None;
    let mut case_inline: Option<&str> = None;
    let mut kernel_name: Option<&str> = None;
    let mut islands: usize = 3;
    let mut g13_mode = true;
    let mut opt_level = OptLevel::O2 { unroll_factor: 4 };

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--seed" => {
                i += 1;
                seed_path = args.get(i).map(String::as_str);
            }
            "--case" | "-c" => {
                i += 1;
                case_path = args.get(i).map(String::as_str);
            }
            "--case-json" => {
                i += 1;
                case_inline = args.get(i).map(String::as_str);
            }
            "--kernel" | "-k" => {
                i += 1;
                kernel_name = args.get(i).map(String::as_str);
            }
            "--islands" => {
                i += 1;
                let Some(v) = args.get(i).and_then(|s| s.parse::<usize>().ok()) else {
                    println!("{}", err_json("args", "--islands expects an integer"));
                    return ExitCode::FAILURE;
                };
                islands = v.clamp(1, 8);
            }
            "--g13" => g13_mode = true,
            "--ptx" => g13_mode = false,
            "--O0" => opt_level = OptLevel::O0,
            "--O2" => opt_level = OptLevel::O2 { unroll_factor: 4 },
            other if dir.is_none() && !other.starts_with('-') => dir = Some(other),
            other => {
                println!("{}", err_json("args", &format!("unknown flag `{other}`")));
                return ExitCode::FAILURE;
            }
        }
        i += 1;
    }

    let (Some(dir_str), Some(seed_str)) = (dir, seed_path) else {
        println!(
            "{}",
            err_json(
                "args",
                "usage: fabimacptx archive init <dir> --seed <file.kir|ptx> [--case <f>|--case-json <j>] [--islands 3] [--g13]"
            )
        );
        return ExitCode::FAILURE;
    };

    let src = match read_input(seed_str) {
        Ok(s) => s,
        Err(e) => {
            println!("{}", err_json("read", &e));
            return ExitCode::FAILURE;
        }
    };
    let (module, _) = match parse_module_auto(&src) {
        Ok(v) => v,
        Err((stage, msg)) => {
            println!("{}", err_json(stage, &msg));
            return ExitCode::FAILURE;
        }
    };
    let kernel = match select_kernel(&module, kernel_name) {
        Ok(k) => k,
        Err(e) => {
            println!("{}", err_json("kernel", &e));
            return ExitCode::FAILURE;
        }
    };
    let case = match load_case_opt(case_path, case_inline) {
        Ok(Some(c)) => c,
        Ok(None) => {
            println!(
                "{}",
                err_json(
                    "args",
                    "archive init requires --case or --case-json to establish an immutable validation contract"
                )
            );
            return ExitCode::FAILURE;
        }
        Err(e) => {
            println!("{}", err_json("case", &e));
            return ExitCode::FAILURE;
        }
    };
    let mode = if g13_mode {
        FloatMode::G13
    } else {
        FloatMode::Ptx
    };
    let mode_label = if g13_mode { "g13" } else { "ptx" };
    let (seed_baseline_global, _) = match run_cpu_case(&module, kernel, &case, mode) {
        Ok(v) => v,
        Err(e) => {
            println!("{}", err_json("interp", &e));
            return ExitCode::FAILURE;
        }
    };
    if case.check.is_some() {
        match verify_output_against_case(&case, &seed_baseline_global, None) {
            Ok(rep) if rep.ok => {}
            Ok(rep) => {
                println!(
                    "{}",
                    err_json(
                        "interp",
                        &format!("seed mismatch (max_ulp={})", rep.max_ulp)
                    )
                );
                return ExitCode::FAILURE;
            }
            Err(e) => {
                println!("{}", err_json("check", &e));
                return ExitCode::FAILURE;
            }
        }
    }

    let metrics = match compile_for_g13(kernel, opt_level, case_tg_threads(Some(&case))) {
        Ok(m) => m,
        Err(e) => {
            println!("{}", err_json("codegen", &e));
            return ExitCode::FAILURE;
        }
    };
    match run_agx_sim_differential(kernel, &metrics, &case, &seed_baseline_global) {
        Ok(rep) if rep.ok => {}
        Ok(rep) => {
            println!(
                "{}",
                err_json(
                    "sim_diff",
                    &format!("seed tier1 sim diverged (sim_ulp={})", rep.max_ulp)
                )
            );
            return ExitCode::FAILURE;
        }
        Err(e) => {
            println!("{}", err_json("sim_diff", &e));
            return ExitCode::FAILURE;
        }
    }

    let archive_dir = Path::new(dir_str);
    if let Err(e) = fs::create_dir_all(archive_dir.join("elites")) {
        println!("{}", err_json("write", &format!("create archive dir: {e}")));
        return ExitCode::FAILURE;
    }
    let kir_text = module.to_string();
    for (fname, bytes) in [
        ("baseline.kir", kir_text.as_bytes()),
        ("baseline.case.json", case.raw_json.as_bytes()),
        ("baseline_out.bin", seed_baseline_global.as_slice()),
    ] {
        if let Err(e) = fs::write(archive_dir.join(fname), bytes) {
            println!("{}", err_json("write", &format!("write {fname}: {e}")));
            return ExitCode::FAILURE;
        }
    }
    let contract = ValidationContract {
        case_hash: case_contract_hash(&case, mode_label),
        baseline_out_hash: format!("{:016x}", fnv1a64(&seed_baseline_global)),
        mode: mode_label.to_owned(),
    };
    if let Err(e) = contract.save(archive_dir) {
        println!("{}", err_json("write", &e));
        return ExitCode::FAILURE;
    }

    let id = Path::new(seed_str)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("seed")
        .to_owned();
    let entry = entry_from_eval(id, "initial seed".to_owned(), 0, &metrics, None);
    let kir_path = archive_dir
        .join("elites")
        .join(format!("{}.kir", entry.hash));
    if let Err(e) = fs::write(&kir_path, module.to_string()) {
        println!("{}", err_json("write", &format!("write seed kir: {e}")));
        return ExitCode::FAILURE;
    }

    let state = ArchiveState {
        islands,
        round: 0,
        stagnant: vec![0; islands],
        elites: vec![entry.clone()],
    };
    if let Err(e) = state.save(archive_dir) {
        println!("{}", err_json("write", &e));
        return ExitCode::FAILURE;
    }
    if let Err(e) = save_insights(archive_dir, &[]) {
        println!("{}", err_json("write", &e));
        return ExitCode::FAILURE;
    }

    println!(
        "{{\"ok\":true,\"dir\":{},\"islands\":{islands},\"elites\":1,\"seed\":{}}}",
        escape(dir_str),
        entry.to_json(Some(archive_dir))
    );
    ExitCode::SUCCESS
}

struct IngestEval {
    id: String,
    thought: String,
    kir_text: String,
    metrics: CompileMetrics,
    uniform_template: Option<(Vec<u8>, Vec<usize>)>,
    cpu_global: Option<Vec<u8>>,
}

fn eval_ingest_cand(
    cand: &CandidateInput,
    kernel_name: Option<&str>,
    case: Option<&CaseSpec>,
    baseline_ref: Option<&[u8]>,
    mode: FloatMode,
    opt_level: OptLevel,
    need_live: bool,
) -> Result<IngestEval, (&'static str, String)> {
    let src = match &cand.src {
        Ok(s) => s.as_str(),
        Err((stage, msg)) => return Err((stage, msg.clone())),
    };
    let (module, _) = parse_module_auto(src)?;
    let kernel = select_kernel(&module, kernel_name).map_err(|e| ("kernel", e))?;
    let mut cpu_global = None;
    if let Some(c) = case {
        let (global, _) = run_cpu_case(&module, kernel, c, mode).map_err(|e| ("interp", e))?;
        let rep = verify_output_against_case(c, &global, baseline_ref).map_err(|e| ("check", e))?;
        if !rep.ok {
            return Err((
                "interp",
                format!(
                    "mismatch (max_ulp={}, count={})",
                    rep.max_ulp, rep.mismatches
                ),
            ));
        }
        cpu_global = Some(global);
    }
    let metrics =
        compile_for_g13(kernel, opt_level, case_tg_threads(case)).map_err(|e| ("codegen", e))?;
    if let (Some(c), Some(ref_global)) = (case, cpu_global.as_deref()) {
        let sim_rep = run_agx_sim_differential(kernel, &metrics, c, ref_global)
            .map_err(|e| ("sim_diff", e))?;
        if !sim_rep.ok {
            return Err((
                "sim_diff",
                format!(
                    "tier1 sim diverged from KIR interp (sim_ulp={}, count={})",
                    sim_rep.max_ulp, sim_rep.mismatches
                ),
            ));
        }
    }
    let uniform_template = if need_live && let Some(c) = case {
        Some(
            pack_uniform_template_for_live(
                kernel,
                metrics.uniform_regs,
                metrics.ntid_uniform_base,
                c,
            )
            .map_err(|e| ("case", e))?,
        )
    } else {
        None
    };
    Ok(IngestEval {
        id: cand.id.clone(),
        thought: cand.thought.clone(),
        kir_text: module.to_string(),
        metrics,
        uniform_template,
        cpu_global,
    })
}

fn cmd_archive_ingest(args: &[String]) -> ExitCode {
    let mut pos: Vec<&str> = Vec::new();
    let mut case_path: Option<&str> = None;
    let mut case_inline: Option<&str> = None;
    let mut kernel_name: Option<&str> = None;
    let mut island_opt: Option<usize> = None;
    let mut g13_mode = true;
    let mut opt_level = OptLevel::O2 { unroll_factor: 4 };
    let mut live_run = false;
    let mut live_iters: u32 = 16;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--case" | "-c" => {
                i += 1;
                case_path = args.get(i).map(String::as_str);
            }
            "--case-json" => {
                i += 1;
                case_inline = args.get(i).map(String::as_str);
            }
            "--kernel" | "-k" => {
                i += 1;
                kernel_name = args.get(i).map(String::as_str);
            }
            "--island" => {
                i += 1;
                let Some(v) = args.get(i).and_then(|s| s.parse::<usize>().ok()) else {
                    println!("{}", err_json("args", "--island expects an integer"));
                    return ExitCode::FAILURE;
                };
                island_opt = Some(v);
            }
            "--g13" => g13_mode = true,
            "--ptx" => g13_mode = false,
            "--O0" => opt_level = OptLevel::O0,
            "--O2" => opt_level = OptLevel::O2 { unroll_factor: 4 },
            "--live" => live_run = true,
            "--iters" => {
                i += 1;
                let Some(v) = args.get(i).and_then(|s| s.parse::<u32>().ok()) else {
                    println!("{}", err_json("args", "--iters expects an integer"));
                    return ExitCode::FAILURE;
                };
                live_iters = v;
            }
            other if !other.starts_with('-') || other == "-" => pos.push(other),
            other => {
                println!("{}", err_json("args", &format!("unknown flag `{other}`")));
                return ExitCode::FAILURE;
            }
        }
        i += 1;
    }

    if pos.len() != 2 {
        println!(
            "{}",
            err_json(
                "args",
                "usage: fabimacptx archive ingest <dir> <ndjson|kir|dir|-> [--case <f>|--case-json <j>] [--island N] [--g13] [--live] [--iters I]"
            )
        );
        return ExitCode::FAILURE;
    }

    let archive_dir = Path::new(pos[0]);
    let source_arg = pos[1];
    let mut state = match ArchiveState::load(archive_dir) {
        Ok(s) => s,
        Err(e) => {
            println!("{}", err_json("archive", &e));
            return ExitCode::FAILURE;
        }
    };
    let contract = match ValidationContract::load(archive_dir) {
        Ok(v) => v,
        Err(e) => {
            println!("{}", err_json("archive", &e));
            return ExitCode::FAILURE;
        }
    };
    let mode_label = if g13_mode { "g13" } else { "ptx" };
    if mode_label != contract.mode {
        println!(
            "{}",
            err_json(
                "case",
                &format!(
                    "float mode `{mode_label}` does not match archive contract mode `{}`",
                    contract.mode
                )
            )
        );
        return ExitCode::FAILURE;
    }

    // Resolve either explicit `--case` or auto-loaded `<archive>/baseline.case.json`, then ALWAYS
    // verify the resolved case against the immutable `validation.json` contract.
    let (case, case_source): (CaseSpec, &str) = match load_case_opt(case_path, case_inline) {
        Ok(Some(c)) => (c, "supplied --case"),
        Ok(None) => {
            let raw = match fs::read_to_string(archive_dir.join("baseline.case.json")) {
                Ok(s) => s,
                Err(e) => {
                    println!(
                        "{}",
                        err_json("archive", &format!("read baseline.case.json: {e}"))
                    );
                    return ExitCode::FAILURE;
                }
            };
            match load_case(&raw) {
                Ok(c) => (c, "archive baseline.case.json"),
                Err(e) => {
                    println!("{}", err_json("case", &e));
                    return ExitCode::FAILURE;
                }
            }
        }
        Err(e) => {
            println!("{}", err_json("case", &e));
            return ExitCode::FAILURE;
        }
    };
    if case_contract_hash(&case, mode_label) != contract.case_hash {
        println!(
            "{}",
            err_json(
                "case",
                &format!(
                    "{case_source} does not match immutable archive validation contract; restore baseline.case.json or init a new archive"
                )
            )
        );
        return ExitCode::FAILURE;
    }

    let baseline_ref: Vec<u8> = match fs::read(archive_dir.join("baseline_out.bin")) {
        Ok(b) => b,
        Err(e) => {
            println!(
                "{}",
                err_json("archive", &format!("read baseline_out.bin: {e}"))
            );
            return ExitCode::FAILURE;
        }
    };
    if format!("{:016x}", fnv1a64(&baseline_ref)) != contract.baseline_out_hash {
        println!(
            "{}",
            err_json(
                "archive",
                "archive baseline_out.bin does not match immutable archive validation contract"
            )
        );
        return ExitCode::FAILURE;
    }
    let case = Some(case);
    let baseline_ref = Some(baseline_ref);

    let elites_snapshot = state.elites.clone();
    let candidates = match load_candidates_with_resolver(source_arg, |parent_ref| {
        // Resolve `parent` by archive hash or id first, then fall back to a filesystem path.
        if let Some(found) = elites_snapshot
            .iter()
            .find(|e| e.hash == parent_ref || e.id == parent_ref)
        {
            let p = archive_dir
                .join("elites")
                .join(format!("{}.kir", found.hash));
            return fs::read_to_string(&p)
                .map_err(|e| format!("read archive elite `{}`: {e}", p.display()));
        }
        fs::read_to_string(parent_ref).map_err(|e| format!("read parent `{parent_ref}`: {e}"))
    }) {
        Ok(c) => c,
        Err(e) => {
            println!("{}", err_json("read", &e));
            return ExitCode::FAILURE;
        }
    };

    let total = candidates.len();
    if total == 0 {
        println!("{}", err_json("archive", "no candidates to ingest"));
        return ExitCode::FAILURE;
    }
    let target_island =
        island_opt.unwrap_or((state.round as usize) % state.islands) % state.islands;
    let mode = if g13_mode {
        FloatMode::G13
    } else {
        FloatMode::Ptx
    };

    let n_threads = thread::available_parallelism()
        .map(std::num::NonZeroUsize::get)
        .unwrap_or(1)
        .min(total);
    let chunk_sz = total.div_ceil(n_threads);
    let mut outcomes = Vec::with_capacity(total);
    thread::scope(|s| {
        let mut handles = Vec::with_capacity(n_threads);
        let base_ref = baseline_ref.as_deref();
        for chunk in candidates.chunks(chunk_sz) {
            let case_ref = case.as_ref();
            handles.push(s.spawn(move || {
                chunk
                    .iter()
                    .map(|c| {
                        eval_ingest_cand(
                            c,
                            kernel_name,
                            case_ref,
                            base_ref,
                            mode,
                            opt_level,
                            live_run,
                        )
                    })
                    .collect::<Vec<_>>()
            }));
        }
        for h in handles {
            if let Ok(part) = h.join() {
                outcomes.extend(part);
            }
        }
    });

    let mut fail_hist: BTreeMap<&'static str, usize> = BTreeMap::new();
    let mut rejected_dups = 0usize;
    let mut seen_batch: BTreeSet<String> = BTreeSet::new();
    let mut novel_valid: Vec<IngestEval> = Vec::new();

    for res in outcomes {
        match res {
            Ok(ev) => {
                let h = format!("{:016x}", ev.metrics.code_hash);
                if (!live_run && state.has_hash_in_island(target_island, &h))
                    || !seen_batch.insert(h)
                {
                    rejected_dups += 1;
                    continue;
                }
                novel_valid.push(ev);
            }
            Err((stage, _)) => {
                *fail_hist.entry(stage).or_insert(0) += 1;
            }
        }
    }

    // Optional live Apple Silicon timing on newly accepted novel candidates.
    // Explicitly distinguish untested (`None`), passed (`Some(true)`), and failed (`Some(false)`);
    // candidates that fail live validation are NEVER inserted into the archive.
    let mut live_p50: Vec<Option<u64>> = vec![None; novel_valid.len()];
    let mut live_status: Vec<Option<bool>> = vec![None; novel_valid.len()];
    let mut live_meta = String::new();
    if live_run
        && !novel_valid.is_empty()
        && let Some(ref c) = case
    {
        let live_n = novel_valid.len().min(MAX_LIVE_BATCH_KERNELS);
        let mut live_inputs = Vec::with_capacity(live_n);
        for ev in novel_valid.iter().take(live_n) {
            if let Some((ref tmpl, ref rebase)) = ev.uniform_template {
                live_inputs.push(LiveKernelInput {
                    id: ev.id.clone(),
                    binary: ev.metrics.silicon.clone(),
                    grid: c.launch.grid,
                    block: c.launch.block,
                    uniform_template: tmpl.clone(),
                    rebase_offsets: rebase.clone(),
                });
            }
        }
        let report = match run_live_kir_batch(&c.global_init, &live_inputs, live_iters) {
            Ok(r) => r,
            Err(e) => {
                println!("{}", err_json("live", &e.to_string()));
                return ExitCode::FAILURE;
            }
        };
        let mut live_pass = 0usize;
        let mut live_fail = 0usize;
        for (slot, res) in report.results.iter().enumerate() {
            let chk = match verify_output_against_case(
                c,
                &res.output_global,
                novel_valid[slot].cpu_global.as_deref(),
            ) {
                Ok(r) => r,
                Err(e) => {
                    println!("{}", err_json("live_check", &e));
                    return ExitCode::FAILURE;
                }
            };
            if res.guards_ok && chk.ok {
                live_p50[slot] = Some(res.gpu_p50_ns);
                live_status[slot] = Some(true);
                live_pass += 1;
            } else {
                live_status[slot] = Some(false);
                live_fail += 1;
                *fail_hist.entry("live_verify").or_insert(0) += 1;
            }
        }
        let rc_delta = report
            .post_recovery_count
            .saturating_sub(report.pre_recovery_count);
        let _ = write!(
            live_meta,
            ",\"live\":{{\"dev\":{},\"tested\":{},\"passed\":{live_pass},\"failed\":{live_fail},\"rc_delta\":{rc_delta}}}",
            escape(&report.device_name),
            report.results.len()
        );
    }

    let mut accepted = 0usize;
    for (idx, ev) in novel_valid.into_iter().enumerate() {
        if live_status[idx] == Some(false) {
            continue;
        }
        let entry = entry_from_eval(ev.id, ev.thought, target_island, &ev.metrics, live_p50[idx]);
        let kir_path = archive_dir
            .join("elites")
            .join(format!("{}.kir", entry.hash));
        if state.insert_elite(entry) {
            accepted += 1;
            if let Err(e) = fs::write(&kir_path, ev.kir_text) {
                println!("{}", err_json("write", &format!("write elite kir: {e}")));
                return ExitCode::FAILURE;
            }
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

    if let Err(e) = state.save(archive_dir) {
        println!("{}", err_json("write", &e));
        return ExitCode::FAILURE;
    }

    let best_json = state
        .best_overall()
        .map_or_else(|| "null".to_owned(), |b| b.to_json(Some(archive_dir)));

    let mut out = format!(
        "{{\"ok\":true,\"round\":{},\"island\":{target_island},\"ingested\":{total},\"accepted\":{accepted},\"rejected_dups\":{rejected_dups},\"migrations\":{migrations},\"elites\":{}{live_meta},\"stagnant\":[",
        state.round,
        state.elites.len()
    );
    for (idx, &st) in state.stagnant.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        let _ = write!(out, "{st}");
    }
    out.push_str("],\"fails\":{");
    for (idx, (stage, cnt)) in fail_hist.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        let _ = write!(out, "{}:{cnt}", escape(stage));
    }
    let _ = write!(out, "}},\"best\":{best_json}}}");
    println!("{out}");
    ExitCode::SUCCESS
}

fn cmd_archive_sample(args: &[String]) -> ExitCode {
    let mut dir: Option<&str> = None;
    let mut island_opt: Option<usize> = None;
    let mut n_insp: usize = 2;
    let mut seed_opt: Option<u64> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--island" => {
                i += 1;
                let Some(v) = args.get(i).and_then(|s| s.parse::<usize>().ok()) else {
                    println!("{}", err_json("args", "--island expects an integer"));
                    return ExitCode::FAILURE;
                };
                island_opt = Some(v);
            }
            "--inspirations" => {
                i += 1;
                let Some(v) = args.get(i).and_then(|s| s.parse::<usize>().ok()) else {
                    println!("{}", err_json("args", "--inspirations expects an integer"));
                    return ExitCode::FAILURE;
                };
                n_insp = v.clamp(0, 6);
            }
            "--seed" => {
                i += 1;
                let Some(v) = args.get(i).and_then(|s| s.parse::<u64>().ok()) else {
                    println!("{}", err_json("args", "--seed expects a u64"));
                    return ExitCode::FAILURE;
                };
                seed_opt = Some(v);
            }
            other if dir.is_none() && !other.starts_with('-') => dir = Some(other),
            other => {
                println!("{}", err_json("args", &format!("unknown flag `{other}`")));
                return ExitCode::FAILURE;
            }
        }
        i += 1;
    }

    let Some(dir_str) = dir else {
        println!(
            "{}",
            err_json(
                "args",
                "usage: fabimacptx archive sample <dir> [--island N] [--inspirations 2] [--seed S]"
            )
        );
        return ExitCode::FAILURE;
    };
    let archive_dir = Path::new(dir_str);
    let mut state = match ArchiveState::load(archive_dir) {
        Ok(s) => s,
        Err(e) => {
            println!("{}", err_json("archive", &e));
            return ExitCode::FAILURE;
        }
    };
    if state.elites.is_empty() {
        println!("{}", err_json("archive", "archive has no elites"));
        return ExitCode::FAILURE;
    }
    let insights = match load_insights(archive_dir) {
        Ok(v) => v,
        Err(e) => {
            println!("{}", err_json("archive", &e));
            return ExitCode::FAILURE;
        }
    };

    let target_island =
        island_opt.unwrap_or((state.round as usize) % state.islands) % state.islands;
    let stagnant_rounds = state.stagnant.get(target_island).copied().unwrap_or(0);
    let stagnated = stagnant_rounds >= STAGNATION_THRESHOLD;
    let mode_str = if stagnated { "explore" } else { "refine" };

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
    let _ = state.save(archive_dir);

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
    let contrastive_json = if ranked.len() >= 2
        && let (Some(&win), Some(&lose)) = (ranked.first(), ranked.last())
        && win.hash != lose.hash
    {
        let d_si = win.si_b as isize - lose.si_b as isize;
        let d_gprs = i32::from(win.gprs) - i32::from(lose.gprs);
        let d_cyc = win.est_cyc as i64 - lose.est_cyc as i64;
        let d_wait = win.wait as isize - lose.wait as isize;
        let d_ns = match (win.p50_ns, lose.p50_ns) {
            (Some(w), Some(l)) => format!(",\"p50_ns\":{}", w as i64 - l as i64),
            _ => String::new(),
        };
        format!(
            ",\"contrastive\":{{\"winner\":{},\"loser\":{},\"delta\":{{\"si_b\":{d_si},\"gprs\":{d_gprs},\"est_cyc\":{d_cyc},\"wait\":{d_wait}{d_ns}}}}}",
            win.to_json(Some(archive_dir)),
            lose.to_json(Some(archive_dir))
        )
    } else {
        String::new()
    };

    let mut out = format!(
        "{{\"ok\":true,\"round\":{},\"island\":{target_island},\"stagnant_rounds\":{stagnant_rounds},\"stagnated\":{stagnated},\"mode\":\"{mode_str}\",\"parent\":{},\"inspirations\":[",
        state.round,
        parent.to_json(Some(archive_dir))
    );
    for (idx, insp) in inspirations.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        out.push_str(&insp.to_json(Some(archive_dir)));
    }
    out.push(']');
    out.push_str(&contrastive_json);
    out.push_str(",\"insights\":[");
    for (idx, ins) in insights.iter().rev().take(12).rev().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        out.push_str(&escape(ins));
    }
    out.push_str("]}");
    println!("{out}");
    ExitCode::SUCCESS
}

fn cmd_archive_insight(args: &[String]) -> ExitCode {
    if args.len() < 2 {
        println!(
            "{}",
            err_json("args", "usage: fabimacptx archive insight <dir> <text>")
        );
        return ExitCode::FAILURE;
    }
    let archive_dir = Path::new(&args[0]);
    let text = args[1..].join(" ");
    let trimmed = text.trim();
    if trimmed.is_empty() {
        println!("{}", err_json("args", "insight text must be non-empty"));
        return ExitCode::FAILURE;
    }
    let mut insights = match load_insights(archive_dir) {
        Ok(v) => v,
        Err(e) => {
            println!("{}", err_json("archive", &e));
            return ExitCode::FAILURE;
        }
    };
    if !insights.iter().any(|s| s == trimmed) {
        insights.push(trimmed.to_owned());
        if insights.len() > MAX_INSIGHTS {
            let drop_n = insights.len() - MAX_INSIGHTS;
            insights.drain(0..drop_n);
        }
    }
    if let Err(e) = save_insights(archive_dir, &insights) {
        println!("{}", err_json("write", &e));
        return ExitCode::FAILURE;
    }
    println!(
        "{{\"ok\":true,\"insights_count\":{},\"latest\":{}}}",
        insights.len(),
        escape(trimmed)
    );
    ExitCode::SUCCESS
}

fn cmd_archive_status(args: &[String]) -> ExitCode {
    let Some(dir_str) = args.first() else {
        println!(
            "{}",
            err_json("args", "usage: fabimacptx archive status <dir>")
        );
        return ExitCode::FAILURE;
    };
    let archive_dir = Path::new(dir_str);
    let state = match ArchiveState::load(archive_dir) {
        Ok(s) => s,
        Err(e) => {
            println!("{}", err_json("archive", &e));
            return ExitCode::FAILURE;
        }
    };
    let insights = load_insights(archive_dir).unwrap_or_default();
    let best_json = state
        .best_overall()
        .map_or_else(|| "null".to_owned(), |b| b.to_json(Some(archive_dir)));
    let mut out = format!(
        "{{\"ok\":true,\"islands\":{},\"round\":{},\"elites\":{},\"insights\":{},\"stagnant\":[",
        state.islands,
        state.round,
        state.elites.len(),
        insights.len()
    );
    for (idx, &st) in state.stagnant.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        let _ = write!(out, "{st}");
    }
    let _ = write!(out, "],\"best\":{best_json}}}");
    println!("{out}");
    ExitCode::SUCCESS
}

pub(crate) fn cmd_archive(args: &[String]) -> ExitCode {
    let Some(sub) = args.first().map(String::as_str) else {
        println!(
            "{}",
            err_json(
                "args",
                "archive subcommands: init | ingest | sample | insight | status"
            )
        );
        return ExitCode::FAILURE;
    };
    let rest = &args[1..];
    match sub {
        "init" => cmd_archive_init(rest),
        "ingest" => cmd_archive_ingest(rest),
        "sample" => cmd_archive_sample(rest),
        "insight" => cmd_archive_insight(rest),
        "status" => cmd_archive_status(rest),
        other => {
            println!(
                "{}",
                err_json("args", &format!("unknown archive subcommand `{other}`"))
            );
            ExitCode::FAILURE
        }
    }
}
