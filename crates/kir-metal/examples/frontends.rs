// SPDX-License-Identifier: MIT OR Apache-2.0
//! Common compiler timer for the guarded PTX, AIR and Native KIR scaling fixtures.
use agx_codegen::{FpPolicy, ScoreboardPolicy};
use kir_eval::{ArenaArg, Compiler, Launch, OptLevel, json::hex_encode};
use std::{env, fs, time::Instant};

#[cfg(all(target_os = "macos", feature = "live-iogpu"))]
#[path = "frontends/resident.rs"]
mod resident;

fn main() -> Result<(), String> {
    let args: Vec<_> = env::args().skip(1).collect();
    let [path, entry, groups, width, x, y, z, len, mode, extra @ ..] = args.as_slice() else {
        return Err("expected source entry groups width x y z bytes mode".into());
    };
    let planned = mode.starts_with("plan-");
    let mode = mode.strip_prefix("plan-").unwrap_or(mode);
    if mode != "resident" && !extra.is_empty() {
        return Err("unexpected arguments".into());
    }
    let source = fs::read_to_string(path).map_err(|e| e.to_string())?;
    let number = |s: &str| s.parse::<u32>().map_err(|e| e.to_string());
    let launch = Launch {
        grid: [number(groups)?, 1, 1],
        block: [256, 1, 1],
        ..Default::default()
    };
    let offsets = [
        number(x)? as usize,
        number(y)? as usize,
        number(z)? as usize,
    ];
    let [x, y, z] = offsets;
    let length = number(len)? as usize;
    if x != 256 || y < x + 516 || z < y + 516 || length < z + 260 {
        return Err("invalid guarded layout".into());
    }
    let bindings = [
        ArenaArg::Offset(x),
        ArenaArg::Offset(y),
        ArenaArg::Offset(z),
        ArenaArg::Word(number(width)?),
    ];
    let opt = OptLevel::O3 {
        fp_policy: FpPolicy::Strict,
        schedule: None,
        scoreboard: ScoreboardPolicy::BatchSlotZero,
    };
    #[cfg(all(target_os = "macos", feature = "live-iogpu"))]
    if mode == "resident" {
        return resident::run(&args, &source, launch, length, bindings, opt);
    }
    let (compiler, count) = match mode {
        "inspect" | "proof" => (Compiler::default(), 1),
        "cache" => (Compiler::default(), 22),
        "bypass" => (Compiler::new(0), 22),
        _ => return Err("unknown mode".into()),
    };
    let mut physical = launch;
    let mut builds = Vec::with_capacity(count);
    let mut first = None;
    for _ in 0..count {
        let start = Instant::now();
        let module = compiler.parse(&source).map_err(|e| e.to_string())?;
        let parsed = Instant::now();
        let (actual, metrics, uniforms) = compile(
            &compiler,
            &module,
            entry,
            (launch, length),
            &bindings,
            opt,
            planned,
        )?;
        if !builds.is_empty() && actual != physical {
            return Err("inconsistent launch".into());
        }
        physical = actual;
        let end = Instant::now();
        builds.push([(parsed - start).as_nanos(), (end - parsed).as_nanos()]);
        if uniforms.1 != [0, 8, 16] || uniforms.2.is_some() {
            return Err("unexpected relocations".into());
        }
        let current = (
            metrics.silicon,
            uniforms.0,
            metrics.tier1_binary,
            metrics.launch_specialized,
        );
        if first.as_ref().is_some_and(|s| s != &current) {
            return Err("inconsistent output".into());
        }
        first = Some(current);
    }
    let (shader, uniforms, tier1, specialized) = first.ok_or("no builds")?;
    let stats = compiler.stats();
    let expected = if mode == "cache" { 21 } else { 0 };
    if stats.parse_hits != expected
        || stats.compile_hits != expected
        || stats.parse_misses != count - expected
        || stats.compile_misses != count - expected
    {
        return Err("unexpected cache hits".into());
    }
    let launch = physical;
    let bounds =
        agx_codegen::access::prove_xyz_access(&tier1, &shader, &uniforms, launch.grid[0], 256);
    let fits = bounds
        .is_some_and(|b| b.fits([y - x - 512, z - y - 512, length - z - 256].map(|n| n as u64)));
    let proof = if mode == "proof" {
        // Time only the same check performed during resident session creation.
        // Include decoding and the exact native re-encode, never compiler I/O.
        let mut samples = Vec::new();
        for _ in 0..21 {
            let start = Instant::now();
            for _ in 0..16 {
                let current = agx_codegen::access::prove_xyz_access(
                    std::hint::black_box(&tier1),
                    &shader,
                    &uniforms,
                    launch.grid[0],
                    256,
                );
                if current != bounds {
                    return Err("inconsistent access proof".into());
                }
            }
            samples.push(start.elapsed().as_nanos() / 16);
        }
        let limits = bounds.map_or_else(
            || "null".to_owned(),
            |b| format!("{:?}", [b.read_x, b.read_y, b.write_z]),
        );
        format!(r#","bounds":{limits},"proof_ns":{samples:?}"#)
    } else {
        String::new()
    };
    let groups = launch.grid[0];
    println!(
        r#"{{"groups":{groups},"builds_ns":{builds:?},"code":"{}","usc_hex":"{}","uniform_hex":"{}","fits":{fits},"hits":{},"gprs":{},"specialized":{}{proof}}}"#,
        hex_encode(&shader.code),
        hex_encode(&shader.usc_descriptor),
        hex_encode(&uniforms),
        stats.compile_hits,
        shader.gpr_count,
        specialized
    );
    Ok(())
}

fn compile(
    compiler: &Compiler,
    module: &kir::ir::Module,
    entry: &str,
    geometry: (Launch, usize),
    bindings: &[ArenaArg],
    opt: OptLevel,
    planned: bool,
) -> Result<(Launch, kir_eval::CompileMetrics, kir_eval::LaunchBindings), String> {
    let (launch, len) = geometry;
    if planned {
        #[cfg(feature = "o3-canonical")]
        {
            let plan = compiler
                .plan_arena(module, entry, launch, len, bindings, opt)
                .map_err(|e| e.to_string())?;
            return Ok((plan.launch, plan.metrics, plan.bindings));
        }
        #[cfg(not(feature = "o3-canonical"))]
        return Err("enable o3-canonical".into());
    }
    let (metrics, uniforms) = compiler
        .compile_arena(module, entry, launch, len, bindings, opt)
        .map_err(|e| e.to_string())?;
    Ok((launch, metrics, uniforms))
}
