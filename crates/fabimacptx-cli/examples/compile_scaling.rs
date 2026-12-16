// SPDX-License-Identifier: MIT OR Apache-2.0
//! Offline compilation timer for 256-thread KIR and AIR scaling fixtures.
//! Match the generic AIR, O3 loop and Native KIR benchmark flags.
use agx_codegen::{
    FpPolicy, LowerConfig, OptLevel, ScoreboardPolicy, lower_kir::specialize_launch,
};
use kir_eval::{
    Compiler, case::pack_params_with_base, json::hex_encode, load_case, parse_module_auto,
    select_kernel,
};
use std::{env, fs, time::Instant};

fn main() -> Result<(), String> {
    let args: Vec<_> = env::args().skip(1).collect();
    let [path, name, case_path, next, options @ ..] = args.as_slice() else {
        return Err(
            "usage: compile_scaling module.kir|module.ll entry case.json next-entry [--cache|--bypass]"
                .into(),
        );
    };
    let compiler = match options {
        [] => None,
        [option] if option == "--cache" => Some(Compiler::default()),
        [option] if option == "--bypass" => Some(Compiler::new(0)),
        _ => return Err("expected --cache or --bypass".into()),
    };
    let src = fs::read_to_string(path).map_err(|e| e.to_string())?;
    let air = kir::air::is_air_source(&src);
    if air && (name != next || compiler.is_none()) {
        return Err("AIR timing requires the same entry and --cache or --bypass".into());
    }
    let case = load_case(&fs::read_to_string(case_path).map_err(|e| e.to_string())?)?;
    let config = LowerConfig {
        opt_level: OptLevel::O3 {
            fp_policy: FpPolicy::Strict,
            schedule: None,
            scoreboard: if air && !cfg!(feature = "o3-loops") {
                ScoreboardPolicy::RoundRobin
            } else {
                ScoreboardPolicy::BatchSlotZero
            },
        },
        ..Default::default()
    };
    let next_src = src.replace(&format!("kernel {name} "), &format!("kernel {next} "));
    let mut builds = Vec::with_capacity(23);
    let mut first = None;
    for (src, entry) in std::iter::repeat_n((&src, name), 22).chain([(&next_src, next)]) {
        let start = Instant::now();
        let (parsed, end, mut shader) = if let Some(compiler) = &compiler {
            let module = compiler.parse(src).map_err(|e| e.to_string())?;
            let parsed = Instant::now();
            let built = compiler
                .compile(&module, Some(entry), Some(&case), config.opt_level)
                .map_err(|e| e.to_string())?;
            let end = Instant::now();
            let expected = options[0] == "--cache"
                && !builds.is_empty()
                && (builds.len() <= 21 || name == next);
            let expect_specialization = !air
                || (cfg!(feature = "o3-loops")
                    && ["row_sum", "gemm"]
                        .iter()
                        .any(|prefix| name.starts_with(prefix)));
            if built.metrics.launch_specialized != expect_specialization
                || built.cache_hit != expected
            {
                return Err("unexpected specialization or cache result".into());
            }
            (parsed, end, built.metrics.silicon.clone())
        } else {
            // Original timer excludes the evaluation layer's diagnostic metrics.
            let (module, _) = parse_module_auto(src).map_err(|(_, e)| e)?;
            let kernel = select_kernel(&module, Some(entry))?;
            let parsed = Instant::now();
            let params = pack_params_with_base(kernel, &case, 0)?;
            let bundle = specialize_launch(kernel, config, &params, case.launch().block)
                .ok_or("expected an o3-cooperative shader")?;
            (parsed, Instant::now(), bundle.silicon)
        };
        builds.push([(parsed - start).as_nanos(), (end - parsed).as_nanos()]);
        // Check the emitted program outside both timers.
        shader.name.clear();
        if first.get_or_insert_with(|| shader.clone()) != &shader {
            return Err("inconsistent G13 output".into());
        }
    }
    let shader = first.ok_or("no builds")?;
    let stats = compiler
        .map(|compiler| {
            let c = compiler.stats();
            format!(
                r#","parse_hits":{},"compile_hits":{},"parse_misses":{},"compile_misses":{}"#,
                c.parse_hits, c.compile_hits, c.parse_misses, c.compile_misses
            )
        })
        .unwrap_or_default();
    println!(
        r#"{{"builds_ns":{builds:?},"code":"{}","usc":"{}"{stats}}}"#,
        hex_encode(&shader.code),
        hex_encode(&shader.usc_descriptor)
    );
    Ok(())
}
