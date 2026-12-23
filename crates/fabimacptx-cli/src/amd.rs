// SPDX-License-Identifier: MIT OR Apache-2.0
//! Native, offline AMD code generation. No device discovery or implicit backend fallback.
mod evidence;
use amd_isa::AmdTarget;
use kir::builder::TensorPlan;
use kir::ir::Kernel;
use kir_eval::json::escape;
use std::{fs, process::ExitCode};

// Use disjoint word arrays and exact, small finite floats (also useful
// nonzero integer bit patterns). Test a tail and a whole launch separately.
fn differential(k: &Kernel, p: &Program) -> Result<(), String> {
    use kir::interp::{Launch, pack_params, run};
    let g = match p {
        Program::Reusable(_) => {
            return Err("reusable ABI requires independent launch fixtures".into());
        }
        Program::General(g) => g,
        Program::Tensor(t) => {
            let [na, nb, nc, nd] = t.plan().byte_lengths();
            use kir::ir::Matrix;
            let input = |size: usize, step: usize| {
                let mut out = Vec::with_capacity(size);
                for i in 0..size {
                    if out.len() == size {
                        break;
                    }
                    let neg = i % step == 0;
                    let v = if neg { -1.0f32 } else { 1.0 };
                    match t.plan().input() {
                        Matrix::F16 => {
                            out.extend((if neg { 0xbc00u16 } else { 0x3c00 }).to_le_bytes())
                        }
                        Matrix::Bf16 => out.extend(((v.to_bits() >> 16) as u16).to_le_bytes()),
                        Matrix::Tf32 => out.extend(v.to_le_bytes()),
                        Matrix::F64 => out.extend(f64::from(v).to_le_bytes()),
                        Matrix::U8 => out.push((i * step + 129) as u8),
                    }
                }
                out
            };
            let a = input(na, 3);
            let b = input(nb, 7);
            let c = match t.plan().input() {
                Matrix::U8 => vec![0xff; nc],
                Matrix::F64 => 0.25f64.to_le_bytes().repeat(nc / 8),
                _ => 0.25f32.to_le_bytes().repeat(nc / 4),
            };
            let (d, _) = amd_codegen::simulate_tensor(t, &a, &b, &c).map_err(|e| e.to_string())?;
            let mut cpu = [a, b, c].concat();
            let start = cpu.len();
            cpu.resize(start + nd, 0x5a);
            let params = pack_params(k, &[0, na as u64, (na + nb) as u64, start as u64])
                .map_err(|e| e.to_string())?;
            run(
                k,
                Launch {
                    block: [32, 1, 1],
                    ..Launch::default()
                },
                &params,
                &mut cpu,
                &[],
            )
            .map_err(|e| e.to_string())?;
            if cpu[start..] != d {
                return Err("CPU and decoded MFMA differ".into());
            }
            return Ok(());
        }
    };
    let wide = k
        .blocks
        .iter()
        .flat_map(|b| &b.insts)
        .flat_map(|i| &i.results)
        .any(|d| d.ty == kir::ir::Type::Scalar(kir::ir::Scalar::F64));
    let block = g.logical_block();
    let grid = [2.min(g.max_grid_x()), 1, 1];
    let count = (block[0] * block[1] * grid[0]) as usize;
    for bound in [count, count - 3.min(count / 2)] {
        let mut bytes = Vec::new();
        let mut buffers = Vec::new();
        let mut args = vec![];
        for (i, p) in k.params.iter().enumerate() {
            if p.ty == kir::ir::Type::I64 {
                args.push(bytes.len() as u64);
                buffers.push((bytes.len(), count * if wide { 8 } else { 4 }));
                for j in 0..count {
                    let v = if j % 64 < 32 {
                        ((j + i * 3 + bound) % 17) as f32 - 8.0
                    } else {
                        (1 + j % 7 + i) as f32
                    };
                    if wide {
                        bytes.extend(f64::from(v).to_le_bytes());
                    } else {
                        bytes.extend(v.to_le_bytes());
                    }
                }
            } else if p.ty == kir::ir::Type::I32 {
                args.push(bound as u64)
            } else {
                args.push(1.5f32.to_bits().into())
            }
        }
        let params = pack_params(k, &args).map_err(|e| e.to_string())?;
        let mut cpu = bytes.clone();
        run(
            k,
            Launch {
                block,
                grid,
                ..Launch::default()
            },
            &params,
            &mut cpu,
            &[],
        )
        .map_err(|e| e.to_string())?;
        g.simulate(grid, &params, &mut bytes, &buffers)?;
        if bytes != cpu {
            return Err(format!("CPU and AMD differ for scalar {bound}"));
        }
    }
    Ok(())
}

fn coverage(dir: &str, target: AmdTarget, block: [u32; 3], level: u8) -> Result<(), String> {
    let mut files = fs::read_dir(dir)
        .map_err(|e| e.to_string())?
        .map(|e| e.map(|f| f.path()))
        .collect::<Result<Vec<_>, _>>()
        .map_err(|e| e.to_string())?;
    files.retain(|p| p.extension().is_some_and(|s| s == "ptx"));
    files.sort();
    if files.is_empty() {
        return Err("no PTX modules".into());
    }
    for path in files {
        let name = path
            .file_name()
            .and_then(|s| s.to_str())
            .ok_or("invalid file name")?;
        let source = fs::read_to_string(&path).map_err(|e| e.to_string())?;
        for entry in kir::ptx::text_entries(&source).map_err(|e| e.to_string())? {
            let kernel = entry
                .parse()
                .map_err(|e| e.to_string())
                .and_then(|e| kir::ptx::lower_entry(&e).map_err(|e| e.to_string()));
            let frontend = kernel.is_ok();
            let result = kernel.and_then(|k| compile(&k, target, block, level).map(|p| (k, p)));
            let (stage, reason, bytes, verified) = match result {
                Ok((k, a)) => {
                    let check = differential(&k, &a);
                    let ok = check.is_ok();
                    (
                        a.artifact().report().schedule,
                        check.err().unwrap_or_default(),
                        a.artifact().report().code_bytes,
                        ok,
                    )
                }
                Err(e) => ("rejected", e, 0, false),
            };
            println!(
                r#"{{"file":{},"entry":{},"kir":{frontend},"differential":{verified},"stage":{},"bytes":{bytes},"reason":{}}}"#,
                escape(name),
                escape(entry.name),
                escape(stage),
                escape(&reason)
            );
        }
    }
    Ok(())
}

use amd_codegen::{AmdArtifact, TensorProgram, general};
use kir_eval::{
    CaseSpec, case::pack_params_with_base, load_case, parse_module_auto, run_cpu_with_globals,
    select_kernel, verify_output_against_case,
};

enum Program {
    Reusable(general::ReusableProgram),
    Tensor(TensorProgram),
    General(general::Program),
}
fn simulate_reusable(
    g: &general::ReusableProgram,
    k: &Kernel,
    case: &CaseSpec,
    images: &mut kir::interp::StaticMemory,
    ticks: &mut Option<u32>,
) -> Result<Vec<u8>, String> {
    let arena = case.initial_memory();
    let launch = case.launch();
    let base = images.global.len().next_multiple_of(256);
    let mut global = images.global.clone();
    global.resize(base, 0);
    global.extend_from_slice(arena);
    let params = pack_params_with_base(k, case, base as u64)?;
    let mut ranges = vec![(0, images.global.len())];
    ranges.extend(
        case.buffers()
            .values()
            .map(|&(b, n)| (b as usize + base, n)),
    );
    *ticks = g
        .simulate_grid(
            launch,
            &params,
            &mut global,
            &images.constant,
            &ranges,
            general::RuntimeGrid {
                logical_x: case.logical_grid_x(),
                sync_offset: case.grid_sync_offset().map(|n| base + n as usize),
            },
        )?
        .1;

    let n = images.global.len();
    images.global.copy_from_slice(&global[..n]);
    Ok(global.split_off(base))
}

impl Program {
    fn artifact(&self) -> &AmdArtifact {
        match self {
            Self::Tensor(t) => t.artifact(),
            Self::Reusable(g) => g.artifact(),
            Self::General(g) => g.artifact(),
        }
    }
    fn simulate(
        &self,
        k: &Kernel,
        case: &CaseSpec,
        images: &mut kir::interp::StaticMemory,
        ticks: &mut Option<u32>,
    ) -> Result<Vec<u8>, String> {
        let launch = case.launch();
        let prepare = || -> Result<_, String> {
            let params = pack_params_with_base(k, case, 0)?;
            let buffers = case
                .buffers()
                .values()
                .map(|&(off, len)| (off as usize, len))
                .collect::<Vec<_>>();
            Ok((case.initial_memory().to_vec(), params, buffers))
        };
        match self {
            Self::Reusable(g) => simulate_reusable(g, k, case, images, ticks),
            Self::General(g) => {
                let (mut arena, params, buffers) = prepare()?;
                g.simulate_with_module(launch.grid, &params, &mut arena, &buffers, images)?;
                Ok(arena)
            }
            Self::Tensor(t) => {
                if launch.grid != [1, 1, 1] || launch.block != [32, 1, 1] {
                    return Err("tensor evaluation needs one logical warp".into());
                }
                let (mut arena, params, buffers) = prepare()?;
                let mut slices = vec![];
                let mut seen = std::collections::HashSet::new();
                for (bytes, len) in params
                    .as_chunks::<8>()
                    .0
                    .iter()
                    .zip(t.plan().byte_lengths())
                {
                    let off = u64::from_le_bytes(*bytes) as usize;
                    if !buffers.contains(&(off, len)) || !seen.insert(off) {
                        return Err("tensor arguments require disjoint full tiles".into());
                    }
                    slices.push(off..off + len);
                }
                let (d, _) = amd_codegen::simulate_tensor(
                    t,
                    &arena[slices[0].clone()],
                    &arena[slices[1].clone()],
                    &arena[slices[2].clone()],
                )
                .map_err(|e| e.to_string())?;
                arena[slices[3].clone()].copy_from_slice(&d);
                Ok(arena)
            }
        }
    }
}
fn compile(k: &Kernel, target: AmdTarget, block: [u32; 3], level: u8) -> Result<Program, String> {
    if k.blocks
        .iter()
        .flat_map(|b| &b.insts)
        .any(|i| matches!(i.op, kir::ir::Op::Matrix(..)))
    {
        let plan = TensorPlan::from_kernel(k).map_err(|e| e.to_string())?;
        if level < 6
            && (plan.panels() != 1
                || !matches!(plan.input(), kir::ir::Matrix::F16 | kir::ir::Matrix::Bf16))
        {
            return Err("requires P6 tensor lowering".into());
        }
        if block != [32, 1, 1] && block != [64, 1, 1] {
            return Err("expected one tensor warp".into());
        }
        return amd_codegen::compile_tensor(plan, target, 64)
            .map(Program::Tensor)
            .map_err(|e| e.to_string());
    }
    if level == 0 {
        return Err("baseline requires builder provenance".into());
    }
    general::compile(k, target, block, level >= 5).map(Program::General)
}

fn allocation_json(r: &amd_codegen::CompileReport) -> String {
    format!(
        r#""spills":{},"spill_loads":{},"spill_stores":{},"rematerialized":{},"spill_frame":{}"#,
        r.spill_count, r.spill_loads, r.spill_stores, r.rematerializations, r.spill_frame_bytes
    )
}

const USAGE: &str = "amd profile import|recheck <evidence.json> --out <profiles> | amd coverage <dir> [--stage baseline|p4|p5|p6] | amd compile|disasm|eval <source> [--target gfx942|gfx950] [--entry name] [--block-x N | --block X,Y,Z] [--zero-inactive-down] [--case file] [--specialize | --reusable] [--profile-branches | --collective-split] [--out file.hsaco] [--compose off|inspect|compare|measured] [--evidence file | --profiles file] [--device-stack id] [--expected-launches N [--setup-ns N]]";
fn command(args: &[String]) -> Result<(), String> {
    if let [cmd, rest @ ..] = args
        && cmd == "profile"
    {
        return evidence::command(rest);
    }
    let [cmd, path, options @ ..] = args else {
        return Err(USAGE.into());
    };
    let mut target = AmdTarget::mi350x();
    let mut block = None;
    let mut level = 6;
    let mut entry = None;
    let mut case = None;
    let mut out = None;
    let mut collective_split = false;
    let mut profile_branches = false;
    let mut specialize = false;
    #[cfg(feature = "hardware-fixtures")]
    let mut fixture = None;
    let mut reusable = false;
    let mut evidence_path = None;
    let mut profile_path = None;
    let mut expected = None;
    let mut setup_ns = None;
    let mut explicit_compose = false;
    let mut stack = None;
    let mut compose = "off";
    let mut zero_override = false;
    let mut options = options;
    while !options.is_empty() {
        if options[0] == "--zero-inactive-down" && matches!(cmd.as_str(), "compile" | "disasm") {
            zero_override = true;
            options = &options[1..];
            continue;
        }
        if options[0] == "--reusable" && cmd != "coverage" {
            reusable = true;
            options = &options[1..];
            continue;
        }
        if options[0] == "--collective-split" && cmd == "eval" {
            collective_split = true;
            specialize = true;
            options = &options[1..];
            continue;
        }
        if options[0] == "--profile-branches" && cmd == "eval" {
            profile_branches = true;
            specialize = true;
            options = &options[1..];
            continue;
        }
        if options[0] == "--specialize" && cmd != "coverage" {
            specialize = true;
            options = &options[1..];
            continue;
        }
        let (pair, remaining) = options.split_at(options.len().min(2));
        options = remaining;
        let [flag, v] = pair else {
            return Err(USAGE.into());
        };
        match flag.as_str() {
            "--profiles" if cmd == "eval" => profile_path = Some(v.as_str()),
            "--expected-launches" if cmd == "eval" => {
                let launches = v.parse::<u64>().map_err(|_| "invalid launch count")?;
                if launches == 0 {
                    return Err("expected a positive launch count".into());
                }
                expected = Some(launches);
            }
            "--setup-ns" if cmd == "eval" => {
                setup_ns = Some(v.parse::<u64>().map_err(|_| "invalid extra setup cost")?)
            }
            "--evidence" if cmd == "eval" => evidence_path = Some(v.as_str()),
            "--device-stack" if cmd == "eval" && !v.is_empty() => stack = Some(v.as_str()),
            "--compose"
                if cmd != "coverage"
                    && matches!(v.as_str(), "off" | "inspect" | "compare" | "measured") =>
            {
                explicit_compose = true;
                compose = v
            }
            "--stage" if cmd == "coverage" => {
                level = match v.as_str() {
                    "baseline" => 0,
                    "p4" => 4,
                    "p5" => 5,
                    "p6" => 6,
                    _ => return Err(USAGE.into()),
                }
            }
            "--target" => {
                target = match v.as_str() {
                    "gfx942" => AmdTarget::mi300x(),
                    "gfx950" => AmdTarget::mi350x(),
                    _ => return Err(USAGE.into()),
                }
            }
            "--entry" if cmd != "coverage" => entry = Some(v.as_str()),
            "--block" if cmd != "coverage" => {
                let xyz = v
                    .split(',')
                    .map(str::parse::<u32>)
                    .collect::<Result<Vec<_>, _>>()
                    .map_err(|_| "invalid block")?;
                block = Some(xyz.try_into().map_err(|_| "expected --block X,Y,Z")?);
            }
            "--block-x" => block = Some([v.parse().map_err(|_| "invalid block")?, 1, 1]),
            "--case" if cmd != "coverage" => case = Some(load_case(&super::read_input(v)?)?),
            "--out" if cmd == "compile" => out = Some(v),
            #[cfg(feature = "hardware-fixtures")]
            "--hardware-fixture" if cmd == "eval" => fixture = Some(v),
            _ => return Err(USAGE.into()),
        }
    }
    if let Some(c) = &case {
        if block.is_some_and(|b| b != c.launch().block) {
            return Err("block disagrees with case".into());
        }
        block = Some(c.launch().block);
    }
    let block = block.unwrap_or([64, 1, 1]);
    if !(1..=1024).contains(&block[0]) {
        return Err("invalid block width".into());
    }
    if cmd == "coverage" {
        return coverage(path, target, block, level);
    }
    if profile_path.is_some() && !explicit_compose {
        compose = "measured";
    }
    if (profile_path.is_some() && evidence_path.is_some())
        || (profile_path.is_some() || evidence_path.is_some()) != stack.is_some()
        || (stack.is_some() && compose != "measured")
    {
        return Err(
            "pair one of --profiles or --evidence with --device-stack for measured eval".into(),
        );
    }
    if (expected.is_some() && stack.is_none()) || (setup_ns.is_some() && expected.is_none()) {
        return Err("setup cost requires --expected-launches with measured profiles".into());
    }
    let load_start = stack.map(|_| std::time::Instant::now());
    let mut unavailable = None;
    let profiles = if let Some(path) = profile_path {
        match amd_codegen::compose::Profiles::load(path) {
            Ok(p) => Some(p),
            Err(reason) => {
                unavailable = Some(reason);
                None
            }
        }
    } else {
        evidence_path.map(evidence::load).transpose()?
    };
    let mut setup = load_start.map(|t| t.elapsed()).unwrap_or_default();
    if compose != "off" && (specialize || out.is_some()) {
        return Err("composition requires case-independent checked dispatch".into());
    }
    if zero_override && (!reusable || case.is_some()) {
        return Err("--zero-inactive-down requires --reusable without --case".into());
    }
    if reusable && (specialize || out.is_some()) {
        return Err("--reusable requires checked dispatch without specialization".into());
    }
    if !matches!(cmd.as_str(), "eval" | "compile" | "disasm") {
        return Err(USAGE.into());
    }
    let src = super::read_program(path)?;
    let mut before_link = None;
    let module = if path.ends_with(".ptx")
        && let Some(name) = entry
    {
        let item = kir::ptx::text_entries(&src)
            .map_err(|e| e.to_string())?
            .into_iter()
            .find(|e| e.name == name)
            .ok_or("entry not found")?;
        let mut k = kir::ptx::lower_entry(&item.parse().map_err(|e| e.to_string())?)
            .map_err(|e| e.to_string())?;
        if case.as_ref().is_some_and(|c| c.needs_linked_data(&k)) {
            if reusable {
                before_link = Some(k.clone());
            }
            // Indirect loads can reach module-scope storage that the PTX
            // entry never names. Resolve it from the original module for
            // both interpreters before computing the launch ABI.
            let (linked, _) = parse_module_auto(&src).map_err(|(_, e)| e)?;
            for d in linked.kernels.into_iter().flat_map(|f| f.data) {
                if let Some(old) = k
                    .data
                    .iter()
                    .find(|old| old.name == d.name && old.space == d.space)
                {
                    if old != &d {
                        return Err(format!("inconsistent module data for {}", d.name));
                    }
                } else {
                    k.data.push(d);
                }
            }
            k.verify().map_err(|e| e.to_string())?;
        }
        kir::ir::Module { kernels: vec![k] }
    } else {
        parse_module_auto(&src).map_err(|(_, e)| e)?.0
    };
    let k = select_kernel(&module, entry)?;
    let bound = case
        .as_ref()
        .map(|case| case.bind_kernel(&module, k))
        .transpose()?;
    let selected = bound.as_deref().unwrap_or(k);
    // Audit the original protocol on this exact launch. The rewrite only
    // receives CFG positions, never the observed partial sums.
    let audited = if specialize
        && selected.uses_reserved_shared()
        && selected.blocks.iter().flat_map(|b| &b.insts).any(|i| {
            matches!(
                i.op,
                kir::ir::Op::Atomic {
                    kind: kir::ir::Atomic::Or,
                    ..
                }
            )
        }) {
        let c = case.as_ref().ok_or("requires launch case")?;
        let mut mem = c.static_memory(&module)?;
        let base = mem.global.len().next_multiple_of(256);
        let params = pack_params_with_base(k, c, base as u64)?;
        mem.global.resize(base, 0);
        mem.global.extend_from_slice(c.initial_memory());
        Some(
            kir::interp::ordered_rendezvous(
                selected,
                c.launch(),
                &params,
                &mut mem.global,
                &mem.constant,
                kir::interp::FloatMode::Ptx,
            )
            .map_err(|e| format!("unsupported rendezvous: {e}"))?,
        )
    } else {
        None
    };
    let checked_rendezvous = audited.is_some();
    let split = if collective_split {
        if profile_branches || checked_rendezvous {
            return Err("incompatible split barrier modes".into());
        }
        let c = case.as_ref().ok_or("requires launch case")?;
        let mut mem = c.static_memory(&module)?;
        let base = mem.global.len().next_multiple_of(256);
        let params = pack_params_with_base(k, c, base as u64)?;
        mem.global.resize(base, 0);
        mem.global.extend_from_slice(c.initial_memory());
        let mut out = kir::interp::collective_split(
            selected,
            c.launch(),
            &params,
            &mut mem.global,
            &mem.constant,
            kir::interp::FloatMode::Ptx,
        )
        .map_err(|e| e.to_string())?;
        // After the audited rendezvous the timeout path is dead.
        // Leave clocks undefined so an observable use still fails.
        for i in out.blocks.iter_mut().flat_map(|b| &mut b.insts) {
            if i.op == kir::ir::Op::Special(kir::ir::Special::GlobalTimer) {
                i.op = kir::ir::Op::Undef;
            }
        }
        out.verify().map_err(|e| e.to_string())?;
        Some(out)
    } else {
        None
    };
    let selected = audited.as_ref().or(split.as_ref()).unwrap_or(selected);
    let zero_down = zero_override
        || selected
            .blocks
            .iter()
            .flat_map(|b| &b.insts)
            .any(|i| i.op == kir::ir::Op::Shuffle(kir::ir::Shuffle::DownZero));
    let mut composition = String::new();
    let linked = before_link.is_some();
    let mut prepared = None;
    let mut comparison = None;
    let mut decision = String::new();
    let p = if reusable {
        // Module allocations supplied by the case are dispatch data only.
        let mut kernel = before_link.unwrap_or_else(|| k.clone());
        if zero_down {
            for i in kernel.blocks.iter_mut().flat_map(|b| &mut b.insts) {
                if i.op == kir::ir::Op::Shuffle(kir::ir::Shuffle::Down) {
                    i.op = kir::ir::Op::Shuffle(kir::ir::Shuffle::DownZero);
                }
            }
        }
        // Grid bindings belong exclusively to dispatch. Compile the original KIR.
        let program = if compose == "compare" {
            let (control, plan) = amd_codegen::compose::Candidates::compile_reusable_comparison(
                &kernel, target, block,
            )?;
            comparison = Some(plan);
            control
        } else {
            general::compile_reusable(&kernel, target, block)?
        };
        prepared = Some(kernel);
        Program::Reusable(program)
    } else if specialize {
        let case = case.as_ref().ok_or("--specialize requires --case")?;
        let (params, fields) = kir_eval::case::pack_params_with_relocations(k, case)?;
        let buffers = case
            .buffers()
            .values()
            .map(|&(base, len)| (base as usize, len))
            .collect::<Vec<_>>();
        if profile_branches {
            if checked_rendezvous || zero_down || !case.descriptors().is_empty() {
                return Err("incompatible branch profile".into());
            }
            let mut mem = case.static_memory(&module)?;
            let base = mem.global.len().next_multiple_of(256);
            let training = pack_params_with_base(k, case, base as u64)?;
            mem.global.resize(base, 0);
            mem.global.extend_from_slice(case.initial_memory());
            let profile = kir::interp::profile_branches(
                selected,
                case.launch(),
                &training,
                &mem.global,
                &mem.constant,
            )
            .map_err(|e| e.to_string())?;
            Program::General(general::compile_profiled(
                selected,
                target,
                case.launch(),
                &params,
                &buffers,
                &fields,
                profile,
            )?)
        } else {
            Program::General(general::compile_with_descriptors(
                selected,
                target,
                case.launch(),
                &params,
                &buffers,
                &fields,
                case.descriptors(),
            )?)
        }
    } else {
        compile(selected, target, block, level)?
    };
    let plan_start = expected.map(|_| std::time::Instant::now());
    let candidates = if comparison.is_some() {
        comparison
    } else if compose != "off" {
        let original = prepared.as_ref().unwrap_or(k);
        let mut plan =
            amd_codegen::compose::Candidates::build(original, target, block, compose == "inspect")?;
        if compose != "inspect" {
            plan = match &p {
                Program::Reusable(g) => plan.with_scalarization(original, g)?,
                Program::General(g) => plan.with_general(original, g)?,
                Program::Tensor(_) => plan,
            };
        }
        Some(plan)
    } else {
        None
    };
    if let Some(t) = plan_start {
        setup += t.elapsed();
    }
    let a = p.artifact();
    if let Some(c) = &case {
        let grid = c.launch().grid;
        if let Program::General(g) = &p {
            g.validate_indices(c.initial_memory())?;
        }
        if let Program::General(g) = &p
            && g.requires_zero_counter()
            && c.static_memory(&module)?.global.get(..4) != Some(&[0; 4])
        {
            return Err("serialized ticket requires a zero module counter".into());
        }
        if let Program::General(g) = &p
            && let Some(base) = g.printf_counter()
            && c.static_memory(&module)?.global.get(base..base + 4) != Some(&[0; 4])
        {
            return Err("printf requires an empty record log".into());
        }
        if (!specialize && !reusable && grid[1..] != [1, 1])
            || grid[0] == 0
            || (!specialize && grid[0] > a.contract().max_grid_x)
            || (matches!(p, Program::Tensor(_)) && block != [32, 1, 1])
        {
            return Err("case disagrees with AMD launch contract".into());
        }
    }
    if cmd == "disasm" {
        let info = a.hsaco_info();
        let bytes =
            &a.hsaco_bytes()[info.code_file_offset..info.code_file_offset + info.code_bytes];
        let code = amd_isa::decode_program(target.arch(), bytes).map_err(|e| e.to_string())?;
        println!("{}", amd_isa::disassemble_program(target.arch(), &code));
        return Ok(());
    }
    let mut virtual_ticks = match &p {
        Program::General(g) => g.virtual_ticks(),
        _ => None,
    };
    let mut messages = String::new();
    if cmd == "eval" {
        let c = case.as_ref().ok_or("eval requires --case")?;
        let mut images = c.static_memory(&module)?;
        #[cfg(feature = "hardware-fixtures")]
        if fixture.is_some() {
            if specialize || target != AmdTarget::mi350x() {
                return Err("hardware fixture requires general gfx950".into());
            }
            amd_codegen::sim::fixture::begin();
        }
        let got = p.simulate(k, c, &mut images, &mut virtual_ticks)?;
        #[cfg(feature = "hardware-fixtures")]
        let trace = fixture.map(|path| (path, amd_codegen::sim::fixture::finish()));
        #[cfg(feature = "hardware-fixtures")]
        let mut challenger_traces = Vec::new();
        let mut globals_ok = false;
        let reference = run_cpu_with_globals(&module, k, c, kir::interp::FloatMode::Ptx, |cpu| {
            globals_ok = cpu.get(..images.global.len()) == Some(&images.global)
        })?;
        let lines = kir::printf::messages(k, &images.global).map_err(|e| e.to_string())?;
        if !globals_ok || lines != reference.messages {
            return Err("AMD differs from KIR module output".into());
        }
        messages = lines
            .iter()
            .map(|s| escape(s))
            .collect::<Vec<_>>()
            .join(",");
        if let Some(ticks) = virtual_ticks
            && reference.issued_steps != Some(u64::from(ticks))
        {
            return Err("virtual clock differs from KIR issue count".into());
        }
        let cpu = reference.output;
        if let Some(plan) = &candidates
            && compose != "inspect"
        {
            let params = pack_params_with_base(k, c, 0)?;
            let ranges = c
                .buffers()
                .values()
                .map(|&(b, n)| (b as usize, n))
                .collect::<Vec<_>>();
            let input = amd_codegen::compose::Inputs {
                launch: c.launch(),
                params: &params,
                ranges: &ranges,
                arena: c.initial_memory(),
            };
            let mut selected_id = "incumbent";
            let mut detail = unavailable.map_or_else(String::new, |reason| {
                format!(r#","profile_reason":"{reason}""#)
            });
            let mut domain = String::new();
            // Run externally bound alternatives through the exact loader
            // used for the incumbent. Keep their timings out of flat profiles.
            let external = matches!(&p, Program::Reusable(g) if g.uses_panel_dispatch())
                || plan
                    .checked_program()
                    .is_some_and(|g| g.uses_virtual_clock())
                || linked
                || !k.data.is_empty()
                || c.logical_grid_x().is_some()
                || c.grid_sync_offset().is_some()
                || !images.global.is_empty()
                || !images.constant.is_empty()
                || selected != prepared.as_ref().unwrap_or(k);
            let status = if external
                && compose == "compare"
                && let Some(candidate) = plan.checked_program()
            {
                let mut initial = c.static_memory(&module)?;
                #[cfg(feature = "hardware-fixtures")]
                if fixture.is_some() {
                    amd_codegen::sim::fixture::begin();
                }
                let mut candidate_ticks = None;
                let actual =
                    simulate_reusable(candidate, k, c, &mut initial, &mut candidate_ticks)?;
                #[cfg(feature = "hardware-fixtures")]
                if fixture.is_some() {
                    challenger_traces
                        .push((amd_codegen::sim::fixture::finish()?, candidate.artifact()));
                }
                if candidate_ticks != virtual_ticks {
                    return Err("alternative differs from KIR issue count".into());
                }
                if actual != got || actual != cpu || initial.global != images.global {
                    return Err("checked alternative differs on linked module".into());
                }
                "decoded_pass"
            } else if external {
                "external_bindings"
            } else if let Err(reason) = plan.eligible(&input) {
                reason
            } else {
                let key_start = expected.map(|_| std::time::Instant::now());
                let w = plan.workload(a, &input, stack.unwrap_or(""), "resident")?;
                domain.clone_from(&w.domain);
                let mut choice = 0;
                if let Some(profiles) = &profiles {
                    if let Some(t) = key_start {
                        setup += t.elapsed();
                    }
                    (choice, detail) = evidence::selection(profiles, &w, expected, setup_ns, setup);
                }
                if compose == "compare" {
                    for (j, variant) in plan.artifacts().iter().enumerate() {
                        #[cfg(feature = "hardware-fixtures")]
                        if fixture.is_some() {
                            amd_codegen::sim::fixture::begin();
                        }
                        let actual = plan.simulate(j, &input)?;
                        #[cfg(feature = "hardware-fixtures")]
                        if fixture.is_some() {
                            challenger_traces.push((amd_codegen::sim::fixture::finish()?, variant));
                        }
                        if actual != got || actual != cpu {
                            return Err(format!(
                                "{} differs from the original program",
                                variant.report().schedule
                            ));
                        }
                    }
                    "decoded_pass"
                } else if choice > 0 {
                    let actual = plan.simulate(choice - 1, &input)?;
                    if actual != got || actual != cpu {
                        return Err("measured program differs from original".into());
                    }
                    selected_id = plan.id(choice - 1);
                    "decoded_pass"
                } else if profiles.is_some() {
                    "no_confirmed_win"
                } else {
                    "no_profile"
                }
            };
            decision = format!(
                r#","status":"{status}","selected":"{selected_id}","domain":{}{detail}"#,
                escape(&domain)
            );
        }
        let chk = verify_output_against_case(c, &got, Some(&cpu))?;
        if !chk.ok {
            if got != cpu {
                return Err("AMD differs from the KIR interpreter".into());
            }
            return Err(format!("{} expected output mismatches", chk.mismatches));
        }
        #[cfg(feature = "hardware-fixtures")]
        if let Some((path, trace)) = trace {
            let dir = std::path::Path::new(path);
            trace?.save(dir, a)?;
            for (j, (record, variant)) in challenger_traces.into_iter().enumerate() {
                record.save(&dir.join(format!("candidate-{j}")), variant)?;
            }
        }
    }
    let fault_bytes = match &p {
        Program::General(g) => g.fault_bytes(),
        Program::Tensor(_) => 0,
        Program::Reusable(g) => g
            .fault_bytes_per_group()
            .saturating_mul(case.as_ref().map_or(1, |c| {
                c.launch()
                    .grid
                    .into_iter()
                    .fold(1usize, |n, v| n.saturating_mul(v as usize))
            })),
    };
    if let Some(file) = out {
        if matches!(&p,Program::General(g) if g.requires_lds_audit()) {
            return Err("audited LDS requires decoded execution, cannot export raw HSACO".into());
        }
        if fault_bytes > 0 {
            return Err(
                "trap handling requires a checked dispatch, cannot export raw HSACO".into(),
            );
        }
        fs::write(file, a.hsaco_bytes()).map_err(|e| e.to_string())?;
    }
    let exclusive = matches!(&p,Program::General(g) if g.requires_exclusive_buffers())
        || matches!(&p, Program::Reusable(_));
    let virtual_ticks = virtual_ticks.map_or_else(|| "null".to_owned(), |v| v.to_string());
    let scatter_audit = matches!(&p,Program::General(g) if g.requires_scatter_audit());
    let lds_audit = matches!(&p,Program::General(g) if g.requires_lds_audit())
        || matches!(&p,Program::Reusable(g) if g.requires_lds_audit());
    let index_check = matches!(&p,Program::General(g) if g.requires_index_check());
    let object_hash = agx_codegen::fnv1a64(a.hsaco_bytes());
    let max = a.contract().max_grid_x;
    let (physical, zero_counter) = match &p {
        Program::General(g) => (g.physical_groups(), g.requires_zero_counter()),
        Program::Tensor(_) => (Some(1), false),
        Program::Reusable(g) => (g.physical_groups(), false),
    };
    let physical = physical.map_or_else(|| "null".to_owned(), |v| v.to_string());
    let required_grid = match &p {
        Program::General(g) => g.required_grid(),
        Program::Tensor(_) => Some([1, 1, 1]),
        Program::Reusable(_) => None,
    }
    .map_or_else(|| "null".to_owned(), |[x, y, z]| format!("[{x},{y},{z}]"));
    let logical = match &p {
        Program::General(g) => g.logical_block(),
        Program::Tensor(_) => [32, 1, 1],
        Program::Reusable(g) => g.logical_block(),
    };
    if let Some(plan) = &candidates {
        let facts = plan.analysis();
        let variants=plan.artifacts().iter().enumerate().map(|(j,v)|{
            let r=v.report();
            let hash=agx_codegen::fnv1a64(v.hsaco_bytes());
            format!(r#"{{"id":"{}","fnv1a64":"{hash:016x}","bytes":{},"instructions":{},"vgprs":{},"sgprs":{},"lds":{},{},"waits":{},"block_x":{}}}"# ,plan.id(j),r.code_bytes,r.inst_count,r.vgpr_count,r.sgpr_count,r.lds_bytes,allocation_json(r),r.wait_count,v.contract().block_x)
        }).collect::<Vec<_>>().join(",");
        composition = format!(
            r#","composition":{{"family":"{}","reason":"{}","checks":{:?},"candidates":[{variants}]{decision}}}"#,
            facts.family, facts.reason, facts.checks
        );
    }
    let report = a.report();
    let allocation = allocation_json(report);
    let (instructions, waits, vgprs, sgprs, lds) = (
        report.inst_count,
        report.wait_count,
        report.vgpr_count,
        report.sgpr_count,
        report.lds_bytes,
    );
    println!(
        r#"{{"ok":true,"hsaco_fnv1a64":"{object_hash:016x}","target":{},"schedule":{},"hardware":false,"specialized":{specialize},"profiled_branches":{profile_branches},"collective_split":{collective_split},"zero_inactive_down":{zero_down},"checked_rendezvous":{checked_rendezvous},"simulated":{},"printf":[{messages}],"code_bytes":{},"instructions":{instructions},"waits":{waits},"vgprs":{vgprs},"sgprs":{sgprs},"lds_bytes":{lds},{allocation},"logical_block":{logical:?},"physical_block_x":{},"required_grid":{required_grid},"physical_grid_x":{physical},"fault_bytes":{fault_bytes},"requires_exclusive_buffers":{exclusive},"requires_index_check":{index_check},"virtual_ticks":{virtual_ticks},"requires_scatter_audit":{scatter_audit},"requires_lds_audit":{lds_audit},"requires_zero_counter":{zero_counter},"max_grid_x":{max}{composition}}}"#,
        escape(&target.target_id()),
        escape(a.report().schedule),
        cmd == "eval",
        a.report().code_bytes,
        a.contract().block_x
    );
    Ok(())
}
pub fn run(args: &[String]) -> ExitCode {
    match command(args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("{}", super::err_json("amd", &e));
            ExitCode::FAILURE
        }
    }
}
