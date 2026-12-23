// SPDX-License-Identifier: MIT OR Apache-2.0
use std::path::Path;
use std::process::{Command, Output};

fn invoke(args: &[&str]) -> std::io::Result<Output> {
    Command::new(env!("CARGO_BIN_EXE_fabimacptx"))
        .current_dir(Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples"))
        .arg("amd")
        .args(args)
        .output()
}

#[test]
fn offline_eval_checks_expected_results_and_limits() -> Result<(), Box<dyn std::error::Error>> {
    for target in ["gfx942", "gfx950"] {
        for name in ["vec_add", "saxpy", "shared_reverse", "logical_warps"] {
            let result = invoke(&[
                "eval",
                &format!("kir/{name}.kir"),
                "--case",
                &format!("kir/{name}.case.json"),
                "--target",
                target,
            ])?;
            assert!(
                result.status.success(),
                "{}",
                String::from_utf8_lossy(&result.stderr)
            );
            let out = String::from_utf8(result.stdout)?;
            assert!(
                out.contains(target)
                    && out.contains(r#""simulated":true"#)
                    && out.contains(r#""hardware":false"#)
            );
        }
    }
    for flags in [
        &["--target", "gfx1201"][..],
        &["--live"],
        &["--case", "kir/vec_add.case.json", "--block-x", "64"],
        &["--entry", "missing"],
    ] {
        assert!(
            !invoke(&[&["eval", "kir/vec_add.kir"][..], flags].concat())?
                .status
                .success()
        );
    }
    Ok(())
}

#[test]
fn tensor_coverage_and_disassembly_observe_real_mfma() -> Result<(), Box<dyn std::error::Error>> {
    for (stage, count) in [("baseline", 2), ("p4", 2), ("p5", 2), ("p6", 7)] {
        let r = invoke(&["coverage", "ptx", "--stage", stage])?;
        assert!(r.status.success(), "{}", String::from_utf8_lossy(&r.stderr));
        let out = String::from_utf8(r.stdout)?;
        assert_eq!(
            out.lines()
                .filter(|l| l.contains("tensor_") && l.contains(r#""differential":true"#))
                .count(),
            count
        );
    }
    let r = invoke(&["disasm", "ptx/tensor_mma_k32.ptx"])?;
    assert!(r.status.success());
    assert_eq!(String::from_utf8(r.stdout)?.matches("v_mfma").count(), 2);
    let path = std::env::temp_dir().join(format!("amd-cli-{}.hsaco", std::process::id()));
    let r = invoke(&[
        "compile",
        "kir/saxpy.kir",
        "--out",
        path.to_str().ok_or("temporary path")?,
    ])?;
    assert!(r.status.success());
    let bytes = std::fs::read(&path)?;
    std::fs::remove_file(path)?;
    amd_codegen::verify_hsaco(&bytes, amd_isa::AmdTarget::mi350x())?;
    Ok(())
}

#[test]
fn specialization_requires_case_and_reports_exact_grid() -> Result<(), Box<dyn std::error::Error>> {
    assert!(
        !invoke(&["compile", "kir/shared_reverse.kir", "--specialize"])?
            .status
            .success()
    );
    let r = invoke(&[
        "eval",
        "kir/shared_reverse.kir",
        "--specialize",
        "--case",
        "kir/shared_reverse.case.json",
    ])?;
    assert!(r.status.success(), "{}", String::from_utf8_lossy(&r.stderr));
    let out = String::from_utf8(r.stdout)?;
    assert!(out.contains(r#""specialized":true"#) && out.contains(r#""required_grid":[1,1,1]"#));
    Ok(())
}

#[test]
fn partial_shuffle_zero_is_opt_in_for_each_launch() -> Result<(), Box<dyn std::error::Error>> {
    use std::io::Write;
    use std::process::Stdio;
    let case = include_str!("../../../examples/kir/partial_down.case.json");
    let plain = case.replace(r#""inactive_shuffle_down": "zero","#, "");
    let caller = plain.replace("13, 0]", "13, 13]");
    for (input, zero, pass) in [
        (case, true, true),
        (plain.as_str(), false, false),
        (caller.as_str(), false, true),
    ] {
        let mut child = Command::new(env!("CARGO_BIN_EXE_fabimacptx"))
            .current_dir(Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples"))
            .args([
                "amd",
                "eval",
                "kir/partial_down.kir",
                "--case",
                "-",
                "--specialize",
            ])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()?;
        child
            .stdin
            .take()
            .ok_or("stdin")?
            .write_all(input.as_bytes())?;
        let r = child.wait_with_output()?;
        assert_eq!(
            r.status.success(),
            pass,
            "{}",
            String::from_utf8_lossy(&r.stderr)
        );
        if pass {
            assert!(
                String::from_utf8(r.stdout)?.contains(&format!(r#""zero_inactive_down":{zero}"#))
            );
        } else {
            assert!(String::from_utf8(r.stderr)?.contains("expected output mismatches"));
        }
    }
    Ok(())
}

#[test]
fn split_audit_is_eval_only_and_requires_a_matching_protocol()
-> Result<(), Box<dyn std::error::Error>> {
    let base = [
        "eval",
        "kir/vec_add.kir",
        "--case",
        "kir/vec_add.case.json",
        "--collective-split",
    ];
    for (extra, message) in [
        (&[][..], "collective split barrier"),
        (&["--profile-branches"], "incompatible split barrier modes"),
        (&["--out", "-"], "amd coverage <dir>"),
    ] {
        let r = invoke(&[&base[..], extra].concat())?;
        let err = String::from_utf8(r.stderr)?;
        assert!(!r.status.success() && err.contains(message), "{err}");
    }
    Ok(())
}

#[test]
fn composition_reports_alternatives_and_preserves_default() -> Result<(), Box<dyn std::error::Error>>
{
    use kir_eval::json::parse;
    let cmd = [
        "eval",
        "kir/saxpy.kir",
        "--reusable",
        "--case",
        "kir/saxpy.case.json",
    ];
    let eval = |mode: &str| -> Result<_, Box<dyn std::error::Error>> {
        let r = invoke(&[&cmd[..], &["--compose", mode]].concat())?;
        assert!(r.status.success(), "{}", String::from_utf8_lossy(&r.stderr));
        Ok(parse(&String::from_utf8(r.stdout)?)?.as_obj()?.clone())
    };
    let default = eval("off")?;
    assert!(!default.contains_key("composition"));
    let compared = eval("compare")?;
    assert_eq!(compared["hsaco_fnv1a64"], default["hsaco_fnv1a64"]);
    let plan = compared["composition"].as_obj()?;
    assert_eq!(plan["status"].as_str()?, "decoded_pass");
    assert_eq!(plan["candidates"].as_arr()?.len(), 2);
    assert_eq!(
        eval("inspect")?["composition"].as_obj()?["candidates"]
            .as_arr()?
            .len(),
        0
    );
    assert_eq!(
        eval("measured")?["composition"].as_obj()?["status"].as_str()?,
        "no_profile"
    );
    assert!(
        !invoke(&[
            "compile",
            "kir/saxpy.kir",
            "--compose",
            "compare",
            "--specialize"
        ])?
        .status
        .success()
    );
    Ok(())
}

#[test]
fn amd_module_comparison_replays_initialized_globals_without_flat_dispatch()
-> Result<(), Box<dyn std::error::Error>> {
    use kir_eval::json::parse;
    let run = |operation: &str, mode: &str| -> Result<_, Box<dyn std::error::Error>> {
        let mut args = vec![
            operation,
            "../benchmarks/shared/fixtures/module_bounds.kir",
            "--reusable",
            "--target",
            "gfx950",
            "--compose",
            mode,
        ];
        if operation == "eval" {
            args.extend([
                "--case",
                "../benchmarks/shared/fixtures/module_bounds.case.json",
            ]);
        } else {
            args.extend(["--block-x", "1"]);
        }
        let r = invoke(&args)?;
        assert!(r.status.success(), "{}", String::from_utf8_lossy(&r.stderr));
        Ok(parse(&String::from_utf8(r.stdout)?)?.as_obj()?.clone())
    };
    let compiled = run("compile", "compare")?;
    let evaluated = run("eval", "compare")?;
    let plan = evaluated["composition"].as_obj()?;
    assert_eq!(compiled["hsaco_fnv1a64"], evaluated["hsaco_fnv1a64"]);
    assert_eq!(plan["status"].as_str()?, "decoded_pass");
    assert_eq!(plan["candidates"].as_arr()?.len(), 1);
    assert_eq!(
        plan["candidates"],
        compiled["composition"].as_obj()?["candidates"]
    );
    let measured = run("eval", "measured")?;
    let flat = measured["composition"].as_obj()?;
    assert_eq!(flat["status"].as_str()?, "external_bindings");
    assert_eq!(flat["selected"].as_str()?, "incumbent");
    assert!(flat["candidates"].as_arr()?.is_empty());
    Ok(())
}

#[test]
fn amd_profiles_survive_processes_and_retire_losing_choices()
-> Result<(), Box<dyn std::error::Error>> {
    use amd_codegen::compose::{Package, Route};
    use amd_isa::AmdTarget;
    use kir_eval::json::{escape, hex_encode, parse};
    use std::fs;
    let root = std::env::temp_dir().join(format!("kir-amd-profile-{}", std::process::id()));
    fs::create_dir(&root)?;
    let input = root.join("measurements.json");
    let store = root.join("selection.bin");
    let report = input.to_str().ok_or("report path")?;
    let path = store.to_str().ok_or("profile path")?;
    let args = [
        "eval",
        "kir/saxpy.kir",
        "--reusable",
        "--case",
        "kir/saxpy.case.json",
    ];
    let eval = |extra: &[&str]| -> Result<_, Box<dyn std::error::Error>> {
        let r = invoke(&[&args[..], extra].concat())?;
        assert!(r.status.success(), "{}", String::from_utf8_lossy(&r.stderr));
        Ok(
            parse(&String::from_utf8(r.stdout)?)?.as_obj()?["composition"]
                .as_obj()?
                .clone(),
        )
    };
    let domain = escape(eval(&["--compose", "compare"])?["domain"].as_str()?);
    let module: kir::ir::Module = include_str!("../../../examples/kir/saxpy.kir").parse()?;
    let package = Package::compile(
        &module.kernels[0],
        AmdTarget::mi350x(),
        [8, 1, 1],
        Route::Reusable,
    )?;
    let objects = std::iter::once(package.control())
        .chain(package.candidates().artifacts())
        .map(|p| hex_encode(p.hsaco_bytes()))
        .collect::<Vec<_>>();
    let evidence = |packed: u64| {
        let row = |id: u64| {
            let times = [1200, 1100, packed, packed, 1100, 1200];
            let samples = times.map(|n| vec![n; 11]);
            format!(
                r#"{{"run_id":"run{packed}.{id}","input_id":"input{id}","objective":"resident",
            "device_stack":"synthetic","objects_hex":{objects:?},"domain":{domain},
            "outputs_ok":true,"inputs_ok":true,"guards_ok":true,
            "medians_ns":[[1200,1200],[1100,1100],[{packed},{packed}]],
            "samples_ns":{samples:?},"warmup_ns":{times:?},"p95_ns":{times:?}}}"#
            )
        };
        format!(r#"{{"schema":1,"pairs":[[{},{}]]}}"#, row(1), row(2))
    };
    let cached = ["--profiles", path, "--device-stack", "synthetic"];
    assert_eq!(
        eval(&cached)?["profile_reason"].as_str()?,
        "profile_unavailable"
    );
    fs::write(&input, evidence(1000))?;
    let update = |op: &str| invoke(&["profile", op, report, "--out", path]);
    assert!(update("import")?.status.success());
    assert!(!update("import")?.status.success());
    assert_eq!(eval(&cached)?["selected"].as_str()?, "map_packed");
    let timed = |n: &str| {
        eval(
            &[
                &cached[..],
                &["--expected-launches", n, "--setup-ns", "401"],
            ]
            .concat(),
        )
    };
    assert_eq!(timed("2")?["selected"].as_str()?, "incumbent");
    assert_eq!(timed("3")?["selected"].as_str()?, "map_packed");
    assert_eq!(timed("3")?["break_even_launches"].as_u64()?, 3);
    let stale = eval(&["--profiles", path, "--device-stack", "different"])?;
    assert_eq!(stale["selected"].as_str()?, "incumbent");
    fs::write(&input, evidence(1190))?;
    assert!(update("recheck")?.status.success());
    assert_eq!(eval(&cached)?["profile_reason"].as_str()?, "retired");
    fs::write(&store, b"broken")?;
    assert_eq!(
        eval(&cached)?["profile_reason"].as_str()?,
        "invalid_profile"
    );
    fs::remove_dir_all(&root)?;
    Ok(())
}
