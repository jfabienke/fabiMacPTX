// SPDX-License-Identifier: MIT OR Apache-2.0
//! End-to-end tests for the `fabimacptx` LLM JSON CLI loop (`lower`, `check`, `eval`, `diff`,
//! and disarmed `live-bench`).

use std::io::Write;
use std::path::PathBuf;
use std::process::{Command, Stdio};

fn bin() -> &'static str {
    env!("CARGO_BIN_EXE_fabimacptx")
}

fn examples_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../examples/kir")
}

fn run_cli(args: &[&str], stdin_data: Option<&str>) -> (bool, String, String) {
    let mut cmd = Command::new(bin());
    cmd.env_remove("FABIMACPTX_LIVE_GO")
        .args(args)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    if stdin_data.is_some() {
        cmd.stdin(Stdio::piped());
    }
    let mut child = cmd.spawn().expect("spawn fabimacptx");
    if let Some(input) = stdin_data
        && let Some(mut sin) = child.stdin.take()
    {
        sin.write_all(input.as_bytes()).expect("write stdin");
    }
    let out = child.wait_with_output().expect("wait fabimacptx");
    (
        out.status.success(),
        String::from_utf8_lossy(&out.stdout).trim().to_owned(),
        String::from_utf8_lossy(&out.stderr).trim().to_owned(),
    )
}

#[test]
fn eval_examples_check_interp_and_g13_compile() {
    let ex = examples_dir();

    // 1. saxpy.kir: full check + G13 CPU interp + native G13 -O2 silicon compile
    let (ok, out, _) = run_cli(
        &[
            "eval",
            ex.join("saxpy.kir").to_str().expect("path"),
            "--case",
            ex.join("saxpy.case.json").to_str().expect("path"),
            "--g13",
            "--O2",
        ],
        None,
    );
    assert!(ok, "saxpy eval failed: {out}");
    assert!(out.contains("\"ok\":true"), "{out}");
    assert!(out.contains("\"max_ulp\":0"), "{out}");
    assert!(out.contains("\"si_b\":102"), "{out}");
    assert!(out.contains("\"gprs\":4"), "{out}");
    assert!(out.contains("\"occ_pct\":100"), "{out}");
    assert!(out.contains("\"mix\":{\"f32\":"), "{out}");
    assert!(out.contains("\"hash\":\""), "{out}");

    // 2. vec_add.kir: full check + G13 CPU interp + native G13 -O2 compile
    let (ok, out, _) = run_cli(
        &[
            "eval",
            ex.join("vec_add.kir").to_str().expect("path"),
            "--case",
            ex.join("vec_add.case.json").to_str().expect("path"),
            "--g13",
        ],
        None,
    );
    assert!(ok, "vec_add eval failed: {out}");
    assert!(out.contains("\"ok\":true"), "{out}");
    assert!(out.contains("\"max_ulp\":0"), "{out}");

    // 3. shared_reverse.kir: CPU and Tier-1 with CTA shared memory + barrier
    let (ok, out, _) = run_cli(
        &[
            "eval",
            ex.join("shared_reverse.kir").to_str().expect("path"),
            "--case",
            ex.join("shared_reverse.case.json").to_str().expect("path"),
            "--g13",
        ],
        None,
    );
    assert!(
        ok && out.contains(r#""sim_ok":true"#),
        "shared_reverse eval failed: {out}"
    );
    assert!(out.contains("\"ok\":true"), "{out}");
    assert!(out.contains("\"max_ulp\":0"), "{out}");
}

#[test]
fn lower_check_diff_and_error_reporting_work_over_stdin_and_files() {
    let ptx = r#"
.version 8.0
.target sm_89
.address_size 64
.visible .entry saxpy(
    .param .u32 n, .param .f32 alpha, .param .u64 x_ptr, .param .u64 y_ptr
) {
    .reg .pred %p1; .reg .b32 %r<6>; .reg .f32 %f<4>; .reg .b64 %rd<7>;
    ld.param.u32 %r1, [n];
    ld.param.f32 %f1, [alpha];
    ld.param.u64 %rd1, [x_ptr];
    ld.param.u64 %rd2, [y_ptr];
    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %ntid.x;
    mov.u32 %r4, %tid.x;
    mad.lo.s32 %r5, %r2, %r3, %r4;
    setp.ge.s32 %p1, %r5, %r1;
    @%p1 bra EXIT;
    cvta.to.global.u64 %rd3, %rd1;
    cvta.to.global.u64 %rd4, %rd2;
    mul.wide.s32 %rd5, %r5, 4;
    add.s64 %rd6, %rd3, %rd5;
    ld.global.f32 %f2, [%rd6];
    add.s64 %rd6, %rd4, %rd5;
    ld.global.f32 %f3, [%rd6];
    fma.rn.f32 %f3, %f1, %f2, %f3;
    st.global.f32 [%rd6], %f3;
EXIT:
    ret;
}
"#;
    let (ok, kir_out, err) = run_cli(&["lower", "-"], Some(ptx));
    assert!(ok, "lower failed: {err}");
    assert!(kir_out.starts_with("kir 1\nkernel saxpy "), "{kir_out}");

    // Pipe lowered KIR straight into check via stdin
    let (ok, chk, _) = run_cli(&["check", "-"], Some(&kir_out));
    assert!(ok, "check failed: {chk}");
    assert!(chk.contains("\"ok\":true"), "{chk}");
    assert!(chk.contains("\"name\":\"saxpy\""), "{chk}");

    // diff example saxpy.kir against itself with --case: exact equiv + zero delta
    let ex = examples_dir();
    let saxpy_path = ex.join("saxpy.kir");
    let case_path = ex.join("saxpy.case.json");
    let (ok, diff_out, _) = run_cli(
        &[
            "diff",
            saxpy_path.to_str().expect("path"),
            saxpy_path.to_str().expect("path"),
            "--case",
            case_path.to_str().expect("path"),
            "--g13",
        ],
        None,
    );
    assert!(ok, "diff failed: {diff_out}");
    assert!(diff_out.contains("\"equiv\":true"), "{diff_out}");
    assert!(diff_out.contains("\"same_bin\":true"), "{diff_out}");
    assert!(
        diff_out.contains(
            "\"delta\":{\"si_b\":0,\"gprs\":0,\"occ_pct\":0,\"est_cyc\":0,\"stall_cyc\":0}"
        ),
        "{diff_out}"
    );

    // Negative test 1: bad KIR returns compact verify/parse error JSON
    let (ok, bad, _) = run_cli(
        &["check", "-"],
        Some(
            "kir 1\nkernel broken 0 0 0\nblock ^0\n  %0:i32 = alu add false false rne false false %99 %99\n  ret\nend\n",
        ),
    );
    assert!(!ok);
    assert!(bad.contains("\"ok\":false"), "{bad}");
    assert!(bad.contains("undefined value %99"), "{bad}");

    // Negative test 2: numeric mismatch reports exact first failing index
    let (ok, mis, _) = run_cli(
        &[
            "eval",
            ex.join("vec_add.kir").to_str().expect("path"),
            "--case-json",
            r#"{"grid":[1,1,1],"block":[4,1,1],"bufs":{"a":{"f32":[1,2,3,4]},"b":{"f32":[10,20,30,40]},"c":{"zeros":16}},"params":[{"buf":"a"},{"buf":"b"},{"buf":"c"}],"check":{"buf":"c","max_ulp":0,"f32":[11,22,999,44]}}"#,
            "--g13",
        ],
        None,
    );
    assert!(!ok);
    assert!(mis.contains("\"stage\":\"interp\""), "{mis}");
    assert!(mis.contains("\"idx\":2"), "{mis}");

    // Negative test 3: live-bench and eval --live refuse cleanly in default offline build
    let (ok, live, _) = run_cli(&["live-bench"], None);
    assert!(!ok);
    assert!(live.contains("\"stage\":\"live\""), "{live}");

    let (ok, eval_live, _) = run_cli(
        &[
            "eval",
            saxpy_path.to_str().expect("path"),
            "--case",
            case_path.to_str().expect("path"),
            "--g13",
            "--live",
        ],
        None,
    );
    assert!(!ok);
    assert!(eval_live.contains("\"stage\":\"live\""), "{eval_live}");
}

#[test]
fn batch_evaluates_ndjson_deduplicates_and_histograms_failures() {
    let ex = examples_dir();
    let saxpy_src = std::fs::read_to_string(ex.join("saxpy.kir")).expect("read saxpy.kir");
    let case_path = ex.join("saxpy.case.json");

    // Variant 1: baseline saxpy.kir (uses fma)
    // Variant 2: exact duplicate of baseline (must be deduplicated by code_hash)
    // Variant 3: wrong math (adds x + y instead of alpha * x + y -> fails interp)
    // Variant 4: broken KIR syntax -> fails parse
    // Variant 5: unfused mul + add (valid, distinct binary at -O0; fused to same binary at -O2)
    let wrong_src = saxpy_src.replace(
        "%26:f32 = alu fma false false rne false false %5 %22 %25",
        "%26:f32 = alu add false false rne false false %22 %25",
    );
    let unfused_src = saxpy_src
        .replace(
            "%26:f32 = alu fma false false rne false false %5 %22 %25",
            "%26:f32 = alu mul false false rne false false %5 %22\n  %27:f32 = alu add false false rne false false %26 %25",
        )
        .replace(
            "= store gpu relaxed %24 %26",
            "= store gpu relaxed %24 %27",
        );
    let broken_src = "kir 1\nkernel broken 0 0 0\nblock ^0\n  %0:i32 = alu add false false rne false false %99 %99\n  ret\nend\n";

    let esc = |s: &str| {
        let mut out = String::with_capacity(s.len() + 2);
        out.push('"');
        for ch in s.chars() {
            match ch {
                '"' => out.push_str("\\\""),
                '\\' => out.push_str("\\\\"),
                '\n' => out.push_str("\\n"),
                c => out.push(c),
            }
        }
        out.push('"');
        out
    };

    let ndjson = format!(
        "{{\"id\":\"v1_base\",\"src\":{}}}\n{{\"id\":\"v2_dup\",\"src\":{}}}\n{{\"id\":\"v3_wrong\",\"src\":{}}}\n{{\"id\":\"v4_broken\",\"src\":{}}}\n{{\"id\":\"v5_unfused\",\"src\":{}}}\n",
        esc(&saxpy_src),
        esc(&saxpy_src),
        esc(&wrong_src),
        esc(broken_src),
        esc(&unfused_src)
    );

    // At -O0, v1_base (fma) and v5_unfused (mul+add) compile to 2 distinct binaries.
    let (ok, out_o0, err) = run_cli(
        &[
            "batch",
            "-",
            "--case",
            case_path.to_str().expect("path"),
            "--g13",
            "--O0",
            "--top",
            "4",
        ],
        Some(&ndjson),
    );
    assert!(ok, "batch -O0 failed: stdout={out_o0} stderr={err}");
    assert!(out_o0.contains("\"ok\":true"), "{out_o0}");
    assert!(out_o0.contains("\"total\":5"), "{out_o0}");
    assert!(out_o0.contains("\"valid\":3"), "{out_o0}");
    assert!(out_o0.contains("\"unique\":2"), "{out_o0}");
    assert!(
        out_o0.contains(
            r#""cache":{"parse_hits":1,"parse_misses":4,"compile_hits":1,"compile_misses":2}"#
        ),
        "{out_o0}"
    );
    assert!(out_o0.contains("\"dups\":1"), "{out_o0}");
    assert!(out_o0.contains("\"interp\":1"), "{out_o0}");
    assert!(out_o0.contains("\"parse\":1"), "{out_o0}");
    assert!(out_o0.contains("\"id\":\"v1_base\""), "{out_o0}");
    assert!(out_o0.contains("\"id\":\"v5_unfused\""), "{out_o0}");
    assert!(out_o0.contains("\"pareto\":true"), "{out_o0}");

    // At -O2, peephole FMA fusion turns v5_unfused into the exact same G13 binary as v1_base!
    let (ok, out_o2, _) = run_cli(
        &[
            "batch",
            "-",
            "--case",
            case_path.to_str().expect("path"),
            "--g13",
            "--O2",
            "--top",
            "4",
        ],
        Some(&ndjson),
    );
    assert!(ok, "batch -O2 failed: {out_o2}");
    assert!(out_o2.contains("\"valid\":3"), "{out_o2}");
    assert!(out_o2.contains("\"unique\":1"), "{out_o2}");
    assert!(out_o2.contains("\"dups\":2"), "{out_o2}");

    // Batch with --live refuses cleanly in default offline build.
    let (ok, live_out, _) = run_cli(
        &[
            "batch",
            "-",
            "--case",
            case_path.to_str().expect("path"),
            "--g13",
            "--live",
        ],
        Some(&format!("{{\"id\":\"v1\",\"src\":{}}}\n", esc(&saxpy_src))),
    );
    assert!(!ok);
    assert!(live_out.contains("\"stage\":\"live\""), "{live_out}");
}

#[test]
fn evolve_map_elites_improves_over_o2_and_is_reproducible() {
    let ex = examples_dir();
    let saxpy_path = ex.join("saxpy.kir");
    let case_path = ex.join("saxpy.case.json");

    // 1. Direct --sb batch0 replay on eval saves 2 B (1 wait instruction) vs default -O2 (102 B).
    let (ok, batch0_out, _) = run_cli(
        &[
            "eval",
            saxpy_path.to_str().expect("path"),
            "--case",
            case_path.to_str().expect("path"),
            "--g13",
            "--sb",
            "batch0",
        ],
        None,
    );
    assert!(ok, "eval --sb batch0 failed: {batch0_out}");
    assert!(batch0_out.contains("\"si_b\":100"), "{batch0_out}");
    assert!(batch0_out.contains("\"wait\":2"), "{batch0_out}");

    // 2. MAP-Elites evolve discovers the improvement automatically and exports elites cleanly.
    let out_dir = std::env::temp_dir().join("fabimacptx_evolve_test");
    let _ = std::fs::remove_dir_all(&out_dir);
    let (ok, ev1, err1) = run_cli(
        &[
            "evolve",
            saxpy_path.to_str().expect("path"),
            "--case",
            case_path.to_str().expect("path"),
            "--gens",
            "4",
            "--pop",
            "10",
            "--seed",
            "7",
            "--g13",
            "--out-dir",
            out_dir.to_str().expect("out_dir"),
        ],
        None,
    );
    assert!(ok, "evolve failed: stdout={ev1} stderr={err1}");
    assert!(ev1.contains("\"ok\":true"), "{ev1}");
    assert!(ev1.contains("\"islands\":3"), "{ev1}");
    assert!(ev1.contains("\"bandit_top\":["), "{ev1}");
    assert!(ev1.contains("\"delta\":{\"si_b\":-2"), "{ev1}");
    assert!(ev1.contains("\"wait\":-1"), "{ev1}");
    assert!(out_dir.join("elite_01.kir").is_file());
    assert!(out_dir.join("elites.json").is_file());

    // Re-running with the same seed finds the exact same winning elite hash.
    let (ok, ev2, _) = run_cli(
        &[
            "evolve",
            saxpy_path.to_str().expect("path"),
            "--case",
            case_path.to_str().expect("path"),
            "--gens",
            "4",
            "--pop",
            "10",
            "--seed",
            "7",
            "--g13",
        ],
        None,
    );
    assert!(ok, "evolve repeat failed: {ev2}");
    let extract_first_hash = |s: &str| {
        let marker = "\"elites\":[{\"id\":\"e1\",\"hash\":\"";
        let pos = s.find(marker).expect("elites hash") + marker.len();
        s[pos..pos + 16].to_owned()
    };
    assert_eq!(extract_first_hash(&ev1), extract_first_hash(&ev2));
    let _ = std::fs::remove_dir_all(&out_dir);

    // 3. evolve --live refuses cleanly in default offline build.
    let (ok, ev_live, _) = run_cli(
        &[
            "evolve",
            saxpy_path.to_str().expect("path"),
            "--case",
            case_path.to_str().expect("path"),
            "--gens",
            "1",
            "--pop",
            "4",
            "--live",
        ],
        None,
    );
    assert!(!ok);
    assert!(ev_live.contains("\"stage\":\"live\""), "{ev_live}");
}

#[test]
fn batch_patch_diffs_and_archive_island_loop_work_end_to_end() {
    let ex = examples_dir();
    let saxpy_path = ex.join("saxpy.kir");
    let case_path = ex.join("saxpy.case.json");

    // 1. batch supports AlphaEvolve-style `parent` + `patch` + `thought` without resending full KIR.
    let patch_ndjson = format!(
        "{{\"id\":\"patched_unfused\",\"thought\":\"split fma into mul+add\",\"parent\":\"{}\",\"patch\":[{{\"find\":\"%26:f32 = alu fma false false rne false false %5 %22 %25\",\"replace\":\"%26:f32 = alu mul false false rne false false %5 %22\\n  %27:f32 = alu add false false rne false false %26 %25\"}},{{\"find\":\"= store gpu relaxed %24 %26\",\"replace\":\"= store gpu relaxed %24 %27\"}}]}}\n",
        saxpy_path.to_str().expect("path")
    );
    let (ok, b_out, b_err) = run_cli(
        &[
            "batch",
            "-",
            "--case",
            case_path.to_str().expect("path"),
            "--g13",
            "--O0",
        ],
        Some(&patch_ndjson),
    );
    assert!(ok, "batch patch failed: {b_out} {b_err}");
    assert!(b_out.contains("\"id\":\"patched_unfused\""), "{b_out}");
    assert!(
        b_out.contains("\"thought\":\"split fma into mul+add\""),
        "{b_out}"
    );
    assert!(b_out.contains("\"max_ulp\":0"), "{b_out}");

    // 2. Persistent multi-island archive workflow: init -> insight -> ingest (by hash patch!) ->
    //    novelty rejection -> sample (parent + inspirations + contrastive + insights) -> stagnation.
    let arch_dir = std::env::temp_dir().join("fabimacptx_archive_test");
    let _ = std::fs::remove_dir_all(&arch_dir);
    let arch_str = arch_dir.to_str().expect("arch_dir");

    let (ok, init_out, _) = run_cli(
        &[
            "archive",
            "init",
            arch_str,
            "--seed",
            saxpy_path.to_str().expect("path"),
            "--case",
            case_path.to_str().expect("path"),
            "--islands",
            "2",
            "--g13",
            "--O0",
        ],
        None,
    );
    assert!(ok, "archive init failed: {init_out}");
    assert!(init_out.contains("\"islands\":2"), "{init_out}");
    let seed_hash = {
        let m = "\"hash\":\"";
        let pos = init_out.find(m).expect("seed hash") + m.len();
        init_out[pos..pos + 16].to_owned()
    };

    // Add a ShinkaEvolve insight to the scratchpad.
    let (ok, ins_out, _) = run_cli(
        &[
            "archive",
            "insight",
            arch_str,
            "FMA fusion cuts both code size and GPR count on G13",
        ],
        None,
    );
    assert!(ok, "archive insight failed: {ins_out}");
    assert!(ins_out.contains("\"insights_count\":1"), "{ins_out}");

    // Ingest a candidate patched directly by archive `seed_hash` into island 1 at -O0 (creates 2nd niche).
    let arch_patch = format!(
        "{{\"id\":\"v_split\",\"thought\":\"test unfused mul+add niche\",\"parent\":\"{seed_hash}\",\"patch\":[{{\"find\":\"%26:f32 = alu fma false false rne false false %5 %22 %25\",\"replace\":\"%26:f32 = alu mul false false rne false false %5 %22\\n  %27:f32 = alu add false false rne false false %26 %25\"}},{{\"find\":\"= store gpu relaxed %24 %26\",\"replace\":\"= store gpu relaxed %24 %27\"}}]}}\n"
    );
    let (ok, ing_out, _) = run_cli(
        &[
            "archive",
            "ingest",
            arch_str,
            "-",
            "--case",
            case_path.to_str().expect("path"),
            "--island",
            "1",
            "--g13",
            "--O0",
        ],
        Some(&arch_patch),
    );
    assert!(ok, "archive ingest failed: {ing_out}");
    assert!(ing_out.contains("\"accepted\":1"), "{ing_out}");
    assert!(ing_out.contains("\"elites\":2"), "{ing_out}");

    // Sample prompt packet: must include parent, inspirations, contrastive winner/loser delta, and insights.
    let (ok, samp_out, _) = run_cli(&["archive", "sample", arch_str, "--island", "0"], None);
    assert!(ok, "archive sample failed: {samp_out}");
    assert!(samp_out.contains("\"mode\":\"refine\""), "{samp_out}");
    assert!(samp_out.contains("\"inspirations\":[{"), "{samp_out}");
    assert!(
        samp_out.contains("\"contrastive\":{\"winner\":"),
        "{samp_out}"
    );
    assert!(
        samp_out.contains("FMA fusion cuts both code size and GPR count on G13"),
        "{samp_out}"
    );

    // Feed duplicate seed into island 0 three times -> novelty rejection triggers stagnation ("mode":"explore").
    let dup_ndjson = format!(
        "{{\"id\":\"dup\",\"path\":\"{}\"}}\n",
        saxpy_path.to_str().expect("path")
    );
    for _ in 0..3 {
        let (ok, dup_out, _) = run_cli(
            &[
                "archive",
                "ingest",
                arch_str,
                "-",
                "--case",
                case_path.to_str().expect("path"),
                "--island",
                "0",
                "--g13",
                "--O0",
            ],
            Some(&dup_ndjson),
        );
        assert!(ok, "dup ingest failed: {dup_out}");
        assert!(dup_out.contains("\"rejected_dups\":1"), "{dup_out}");
    }
    let (ok, stag_out, _) = run_cli(&["archive", "sample", arch_str, "--island", "0"], None);
    assert!(ok, "stagnated sample failed: {stag_out}");
    assert!(stag_out.contains("\"stagnated\":true"), "{stag_out}");
    assert!(stag_out.contains("\"mode\":\"explore\""), "{stag_out}");

    let (ok, status_out, _) = run_cli(&["archive", "status", arch_str], None);
    assert!(ok, "archive status failed: {status_out}");
    assert!(status_out.contains("\"insights\":1"), "{status_out}");

    let _ = std::fs::remove_dir_all(&arch_dir);
}

#[test]
fn p0_and_p1_regressions_reject_unsound_lowering_and_enforce_equivalence() {
    let ex = examples_dir();
    let vec_add_src = std::fs::read_to_string(ex.join("vec_add.kir")).expect("read vec_add.kir");
    let saxpy_src = std::fs::read_to_string(ex.join("saxpy.kir")).expect("read saxpy.kir");
    let saxpy_case = ex.join("saxpy.case.json");

    // P0.1a: Saturation attribute on f32 alu must be rejected rather than silently discarded.
    let sat_vec_add = vec_add_src.replace(
        "alu add false false rne false false",
        "alu add false false rne false true",
    );
    let (ok, sat_out, _) = run_cli(&["eval", "-"], Some(&sat_vec_add));
    assert!(!ok, "saturating f32 add must be rejected: {sat_out}");
    assert!(sat_out.contains("\"stage\":\"codegen\""), "{sat_out}");
    assert!(sat_out.contains("sat=true"), "{sat_out}");

    // P0.1b: A strict guard leaves i == n active, so lane 12 writes 25.
    let lt_saxpy = saxpy_src.replace(
        "%16:pred = cmp ge true false %15 %2",
        "%16:pred = cmp lt true false %2 %15",
    );
    let lt_case = std::fs::read_to_string(&saxpy_case)
        .expect("read saxpy case")
        .replace("23.0,1.0,", "23.0,25.0,");
    let (ok, lt_out, _) = run_cli(
        &["eval", "-", "--case-json", &lt_case, "--g13"],
        Some(&lt_saxpy),
    );
    assert!(ok && lt_out.contains("\"sim_ok\":true"), "{lt_out}");

    // P0.2: Both paths must reach the post-dominating store.
    let non_exit_branch = r#"kir 1
kernel joined_store 0 0 16
param n i32 0 4
param out_ptr i64 8 8
block ^0
  %0:i64 = const 0x0
  %1:ptr.param = address %0
  %2:i32 = load gpu relaxed %1
  %3:i64 = const 0x8
  %4:ptr.param = address %3
  %5:i64 = load gpu relaxed %4
  %6:i32 = special tid.x
  %7:pred = cmp ge true false %6 %2
  cond %7 ^2 | ^1
block ^1
  %8:i64 = cvt true true false rne false false %6
  %9:i64 = const 0x4
  %10:i64 = alu mul true true rne false false %8 %9
  %11:i64 = alu add true true rne false false %5 %10
  %12:ptr.global = address %11
  %13:i32 = const 0x1
  = store gpu relaxed %12 %13
  br ^2
block ^2
  %14:i64 = cvt true true false rne false false %6
  %15:i64 = const 0x4
  %16:i64 = alu mul true true rne false false %14 %15
  %17:i64 = alu add true true rne false false %5 %16
  %18:ptr.global = address %17
  %19:i32 = const 0x2
  = store gpu relaxed %18 %19
  ret
end
"#;
    let cf_case = r#"{"block":[4,1,1],"bufs":{"z":{"zeros":16}},"params":[{"u32":2},{"buf":"z"}],"check":{"buf":"z","u32":[2,2,2,2]}}"#;
    let (ok, cf_out, _) = run_cli(
        &["eval", "-", "--case-json", cf_case, "--g13"],
        Some(non_exit_branch),
    );
    assert!(ok && cf_out.contains("\"sim_ok\":true"), "{cf_out}");

    // P0.3: Archive without `check` must still enforce baseline-seed equivalence and reject a
    // degenerate kernel that drops computation (copy input A instead of A + B).
    let no_check_case = r#"{"grid":[1,1,1],"block":[8,1,1],"bufs":{"a":{"f32_lin":[1.0,1.0,8]},"b":{"f32_fill":[10.0,8]},"c":{"zeros":32}},"params":[{"buf":"a"},{"buf":"b"},{"buf":"c"}]}"#;
    let arch_dir = std::env::temp_dir().join("fabimacptx_p03_equiv_test");
    let _ = std::fs::remove_dir_all(&arch_dir);
    let arch_str = arch_dir.to_str().expect("arch_dir");

    let (ok, init_out, _) = run_cli(
        &[
            "archive",
            "init",
            arch_str,
            "--seed",
            ex.join("vec_add.kir").to_str().expect("path"),
            "--case-json",
            no_check_case,
            "--g13",
        ],
        None,
    );
    assert!(ok, "archive init failed: {init_out}");
    assert!(arch_dir.join("baseline_out.bin").is_file());

    // Degenerate kernel: stores A into C instead of A + B (fewer cycles, wrong output!).
    let copy_a_src = vec_add_src
        .replace(
            "  %22:f32 = alu add false false rne false false %18 %21\n",
            "",
        )
        .replace("= store gpu relaxed %24 %22", "= store gpu relaxed %24 %18");
    assert_ne!(copy_a_src, vec_add_src);
    let esc = |s: &str| {
        let mut out = String::with_capacity(s.len() + 2);
        out.push('"');
        for ch in s.chars() {
            match ch {
                '"' => out.push_str("\\\""),
                '\\' => out.push_str("\\\\"),
                '\n' => out.push_str("\\n"),
                c => out.push(c),
            }
        }
        out.push('"');
        out
    };
    let (ok, ing_out, _) = run_cli(
        &[
            "archive",
            "ingest",
            arch_str,
            "-",
            "--case-json",
            no_check_case,
            "--g13",
        ],
        Some(&format!(
            "{{\"id\":\"cheat_copy_a\",\"src\":{}}}\n",
            esc(&copy_a_src)
        )),
    );
    assert!(ok, "archive ingest errored unexpectedly: {ing_out}");
    assert!(
        ing_out.contains("\"accepted\":0"),
        "wrong kernel must NOT be accepted: {ing_out}"
    );
    assert!(ing_out.contains("\"interp\":1"), "{ing_out}");
    let _ = std::fs::remove_dir_all(&arch_dir);

    // P1.2 + P1.3: Offline Tier-1 differential simulation (`sim_ok:true, sim_ulp:0`) AND explicit
    // FpPolicy (`--fp strict` disables FMA contraction vs `--fp contract` fuses it).
    let unfused_saxpy = saxpy_src
        .replace(
            "%26:f32 = alu fma false false rne false false %5 %22 %25",
            "%26:f32 = alu mul false false rne false false %5 %22\n  %27:f32 = alu add false false rne false false %26 %25",
        )
        .replace(
            "= store gpu relaxed %24 %26",
            "= store gpu relaxed %24 %27",
        );
    let (ok, strict_out, _) = run_cli(
        &[
            "eval",
            "-",
            "--case",
            saxpy_case.to_str().expect("path"),
            "--g13",
            "--fp",
            "strict",
        ],
        Some(&unfused_saxpy),
    );
    assert!(ok, "strict eval failed: {strict_out}");
    assert!(strict_out.contains("\"sim_ok\":true"), "{strict_out}");
    assert!(strict_out.contains("\"sim_ulp\":0"), "{strict_out}");
    assert!(strict_out.contains("\"fma_fused\":0"), "{strict_out}");

    let (ok, contract_out, _) = run_cli(
        &[
            "eval",
            "-",
            "--case",
            saxpy_case.to_str().expect("path"),
            "--g13",
            "--fp",
            "contract",
        ],
        Some(&unfused_saxpy),
    );
    assert!(ok, "contract eval failed: {contract_out}");
    assert!(contract_out.contains("\"sim_ok\":true"), "{contract_out}");
    assert!(contract_out.contains("\"fma_fused\":1"), "{contract_out}");
}

#[test]
fn second_review_regressions_address_scaling_archive_contract_mem_barriers_and_flag_order() {
    let ex = examples_dir();
    let vec_add_src = std::fs::read_to_string(ex.join("vec_add.kir")).expect("read vec_add.kir");
    let saxpy_src = std::fs::read_to_string(ex.join("saxpy.kir")).expect("read saxpy.kir");
    let saxpy_case = ex.join("saxpy.case.json");

    // P0.4: Unrepresentable silicon address scaling (`base + idx * 1` or `base + idx * 2` on
    // 32-bit loads) MUST be rejected rather than silently collapsing to `base + idx * 4`.
    let scale_1_kir = vec_add_src.replace("%14:i64 = const 0x4", "%14:i64 = const 0x1");
    let scale_2_kir = vec_add_src.replace("%14:i64 = const 0x4", "%14:i64 = const 0x2");
    for (label, src) in [("scale1", &scale_1_kir), ("scale2", &scale_2_kir)] {
        let (ok, out, _) = run_cli(&["eval", "-"], Some(src));
        assert!(!ok, "{label} must be rejected: {out}");
        assert!(out.contains("\"stage\":\"codegen\""), "{out}");
        assert!(out.contains("shift"), "{out}");
    }

    // P0.5: Archive validation contract closes all three gaps:
    // (1) omitting `--case` on ingest automatically uses `baseline.case.json` and rejects copy-A,
    // (2) renaming input B to `z_in` (sorts after output `c`) STILL rejects copy-A (full-memory compare),
    // (3) changing input data after `archive init` is rejected as a contract mismatch.
    let renamed_case = r#"{"grid":[1,1,1],"block":[8,1,1],"bufs":{"a":{"f32_lin":[1.0,1.0,8]},"c":{"zeros":32},"z_in":{"f32_fill":[10.0,8]}},"params":[{"buf":"a"},{"buf":"z_in"},{"buf":"c"}]}"#;
    let changed_case = r#"{"grid":[1,1,1],"block":[8,1,1],"bufs":{"a":{"f32_lin":[9.0,1.0,8]},"c":{"zeros":32},"z_in":{"f32_fill":[10.0,8]}},"params":[{"buf":"a"},{"buf":"z_in"},{"buf":"c"}]}"#;
    let copy_a_src = vec_add_src
        .replace(
            "  %22:f32 = alu add false false rne false false %18 %21\n",
            "",
        )
        .replace("= store gpu relaxed %24 %22", "= store gpu relaxed %24 %18");
    let esc = |s: &str| {
        let mut out = String::with_capacity(s.len() + 2);
        out.push('"');
        for ch in s.chars() {
            match ch {
                '"' => out.push_str("\\\""),
                '\\' => out.push_str("\\\\"),
                '\n' => out.push_str("\\n"),
                c => out.push(c),
            }
        }
        out.push('"');
        out
    };
    let copy_ndjson = format!("{{\"id\":\"cheat_copy_a\",\"src\":{}}}\n", esc(&copy_a_src));

    let arch_dir = std::env::temp_dir().join("fabimacptx_p05_contract_test");
    let _ = std::fs::remove_dir_all(&arch_dir);
    let arch_str = arch_dir.to_str().expect("arch_dir");

    let (ok, init_out, _) = run_cli(
        &[
            "archive",
            "init",
            arch_str,
            "--seed",
            ex.join("vec_add.kir").to_str().expect("path"),
            "--case-json",
            renamed_case,
            "--g13",
        ],
        None,
    );
    assert!(ok, "archive init failed: {init_out}");
    assert!(arch_dir.join("baseline.kir").is_file());
    assert!(arch_dir.join("baseline.case.json").is_file());
    assert!(arch_dir.join("validation.json").is_file());

    // Gap 1 + Gap 2: omit `--case` AND input buffer `z_in` sorts after output `c` -> MUST reject!
    let (ok, ing_omit, _) = run_cli(
        &["archive", "ingest", arch_str, "-", "--g13"],
        Some(&copy_ndjson),
    );
    assert!(ok, "ingest failed unexpectedly: {ing_omit}");
    assert!(ing_omit.contains("\"accepted\":0"), "{ing_omit}");
    assert!(ing_omit.contains("\"interp\":1"), "{ing_omit}");

    // Gap 3: changed input data on ingest MUST be rejected at `case` stage.
    let (ok, ing_changed, _) = run_cli(
        &[
            "archive",
            "ingest",
            arch_str,
            "-",
            "--case-json",
            changed_case,
            "--g13",
        ],
        Some(&copy_ndjson),
    );
    assert!(!ok, "changed case must be rejected: {ing_changed}");
    assert!(ing_changed.contains("\"stage\":\"case\""), "{ing_changed}");

    // Gap 4 (third-pass): tampering with auto-loaded baseline.case.json MUST be rejected.
    let orig_case_bytes = std::fs::read(arch_dir.join("baseline.case.json")).expect("read case");
    std::fs::write(arch_dir.join("baseline.case.json"), changed_case).expect("tamper case");
    let (ok, ing_tamper_case, _) = run_cli(
        &["archive", "ingest", arch_str, "-", "--g13"],
        Some(&copy_ndjson),
    );
    assert!(
        !ok,
        "tampered auto-loaded case must be rejected: {ing_tamper_case}"
    );
    assert!(
        ing_tamper_case.contains("\"stage\":\"case\""),
        "{ing_tamper_case}"
    );
    std::fs::write(arch_dir.join("baseline.case.json"), orig_case_bytes).expect("restore case");

    // Gap 5 (third-pass): tampering with baseline_out.bin MUST be rejected.
    let mut out_bytes = std::fs::read(arch_dir.join("baseline_out.bin")).expect("read out");
    if let Some(first) = out_bytes.first_mut() {
        *first ^= 0xff;
    }
    std::fs::write(arch_dir.join("baseline_out.bin"), &out_bytes).expect("tamper out");
    let (ok, ing_tamper_out, _) = run_cli(
        &["archive", "ingest", arch_str, "-", "--g13"],
        Some(&copy_ndjson),
    );
    assert!(
        !ok,
        "tampered baseline_out.bin must be rejected: {ing_tamper_out}"
    );
    assert!(
        ing_tamper_out.contains("\"stage\":\"archive\""),
        "{ing_tamper_out}"
    );
    let _ = std::fs::remove_dir_all(&arch_dir);

    // P0.6: System-scope release/acquire and `barrier arrive` MUST be rejected.
    let sys_rel = vec_add_src.replace("= store gpu relaxed", "= store sys release");
    let sys_acq = vec_add_src.replace("%18:f32 = load gpu relaxed", "%18:f32 = load sys acquire");
    let vol_ld = vec_add_src.replace("%18:f32 = load gpu relaxed", "%18:f32 = load gpu volatile");
    let bar_arrive = vec_add_src.replace(
        "  ret\n",
        "  %25:i32 = const 0x0\n  %26:i32 = const 0x20\n  = barrier arrive true true %25 %26\n  ret\n",
    );
    for (label, src) in [
        ("sys_release", &sys_rel),
        ("sys_acquire", &sys_acq),
        ("barrier_arrive", &bar_arrive),
    ] {
        let (ok, out, _) = run_cli(&["eval", "-"], Some(src));
        assert!(!ok, "{label} must be rejected: {out}");
        assert!(out.contains("\"stage\":\"codegen\""), "{out}");
    }

    assert!(run_cli(&["eval", "-"], Some(&vol_ld)).0);

    // P1.5: `--fp strict --O2` and `--O2 --fp strict` must both disable FMA contraction.
    let unfused_saxpy = saxpy_src
        .replace(
            "%26:f32 = alu fma false false rne false false %5 %22 %25",
            "%26:f32 = alu mul false false rne false false %5 %22\n  %27:f32 = alu add false false rne false false %26 %25",
        )
        .replace(
            "= store gpu relaxed %24 %26",
            "= store gpu relaxed %24 %27",
        );
    let (ok1, o1, _) = run_cli(
        &[
            "eval",
            "-",
            "--case",
            saxpy_case.to_str().expect("path"),
            "--g13",
            "--O2",
            "--fp",
            "strict",
        ],
        Some(&unfused_saxpy),
    );
    let (ok2, o2, _) = run_cli(
        &[
            "eval",
            "-",
            "--case",
            saxpy_case.to_str().expect("path"),
            "--g13",
            "--fp",
            "strict",
            "--O2",
        ],
        Some(&unfused_saxpy),
    );
    assert!(ok1 && ok2, "flag order eval failed: {o1} / {o2}");
    assert!(o1.contains("\"fma_fused\":0"), "{o1}");
    assert!(o2.contains("\"fma_fused\":0"), "{o2}");
}

#[test]
fn code_review_regressions_cr01_through_cr08() {
    let dir = examples_dir();
    let vec_add = dir.join("vec_add.kir");
    let saxpy = dir.join("saxpy.kir");
    let saxpy_src = std::fs::read_to_string(&saxpy).expect("read saxpy.kir");
    let saxpy_case = dir.join("saxpy.case.json");

    // CR-01: Uniform descriptor capacity boundary (max 63 half-regs => max 31 full u32 uniforms =
    // 28 param u32s + 3 ntid u32s). Offset 108 (size 4 => 28 param u32s => 62 half-regs) succeeds;
    // offset 112 (size 4 => 29 param u32s => 64 half-regs) MUST be rejected at codegen.
    let make_unif_kir = |last_off: u32| -> String {
        let param_bytes = last_off + 4;
        format!(
            "kir 1\nkernel unif_lim 0 0 {param_bytes}\nparam out i64 0 8\nparam tail i32 {last_off} 4\nblock ^0\n  %0:i64 = const 0x0\n  %1:ptr.param = address %0\n  %2:i64 = load gpu relaxed %1\n  %3:i64 = const {last_off:#x}\n  %4:ptr.param = address %3\n  %5:i32 = load gpu relaxed %4\n  %6:ptr.global = address %2\n  = store gpu relaxed %6 %5\n  ret\nend\n"
        )
    };
    let (ok_fit, out_fit, _) = run_cli(&["eval", "-"], Some(&make_unif_kir(108)));
    assert!(ok_fit, "62 half-regs must compile: {out_fit}");
    let (ok_over, out_over, _) = run_cli(&["eval", "-"], Some(&make_unif_kir(112)));
    assert!(!ok_over, "64 half-regs must be rejected: {out_over}");
    assert!(out_over.contains("\"stage\":\"codegen\""), "{out_over}");

    // CR-01 edge: 1,020-byte param layout + `special ntid.y` MUST reject cleanly before MIR
    // construction without panicking on `u8` uniform index overflow in debug builds.
    let huge_ntid_kir = "\
kir 1
kernel huge_ntid 0 0 1020
param out i64 0 8
block ^0
  %0:i64 = const 0x0
  %1:ptr.param = address %0
  %2:i64 = load gpu relaxed %1
  %3:i32 = special ntid.y
  %4:ptr.global = address %2
  = store gpu relaxed %4 %3
  ret
end
";
    let (ok_huge, out_huge, _) = run_cli(&["eval", "-"], Some(huge_ntid_kir));
    assert!(
        !ok_huge,
        "1020B param + ntid.y must be rejected: {out_huge}"
    );
    assert!(out_huge.contains("\"stage\":\"codegen\""), "{out_huge}");

    // CR-02: G13 simulator flushes f32 subnormal inputs identically to KIR G13 interpreter.
    // 0x00800000 (MIN_POSITIVE) + 0x807fffff (-max subnormal) => 0x00800000 in G13 mode.
    let subnormal_case = r#"{
      "grid":[1,1,1],"block":[1,1,1],
      "bufs":{"a":{"u32":[8388608]},"b":{"u32":[2155872255]},"c":{"zeros":4}},
      "params":[{"buf":"a"},{"buf":"b"},{"buf":"c"}],
      "check":{"buf":"c","u32":[8388608],"max_ulp":0}
    }"#;
    let (ok_g13, out_g13, _) = run_cli(
        &[
            "eval",
            vec_add.to_str().expect("path"),
            "--case-json",
            subnormal_case,
            "--g13",
        ],
        None,
    );
    assert!(
        ok_g13,
        "G13 subnormal FTZ must match sim & interp: {out_g13}"
    );
    assert!(out_g13.contains("\"sim_ok\":true"), "{out_g13}");
    assert!(out_g13.contains("\"sim_ulp\":0"), "{out_g13}");

    // CR-02 edge: SAXPY FMA pre-rounding underflow (`-2^-126 * 2^-126 + 2^-126 = 2^-126 - 2^-252`)
    // MUST flush to +0.0 in BOTH KIR G13 interpreter and AGX Tier-1 simulator.
    let fma_uf_case = r#"{
      "grid":[1,1,1],"block":[1,1,1],
      "bufs":{"x":{"u32":[8388608]},"y":{"u32":[8388608]}},
      "params":[{"u32":1},{"f32":-1.1754943508222875e-38},{"buf":"x"},{"buf":"y"}],
      "check":{"buf":"y","u32":[0],"max_ulp":0}
    }"#;
    let (ok_fma_uf, out_fma_uf, _) = run_cli(
        &[
            "eval",
            saxpy.to_str().expect("path"),
            "--case-json",
            fma_uf_case,
            "--g13",
        ],
        None,
    );
    assert!(
        ok_fma_uf,
        "G13 FMA pre-rounding underflow must match sim & interp: {out_fma_uf}"
    );
    assert!(out_fma_uf.contains("\"sim_ok\":true"), "{out_fma_uf}");
    assert!(out_fma_uf.contains("\"sim_ulp\":0"), "{out_fma_uf}");

    // CR-03: Partial expected-output array MUST be rejected at case load time.
    let partial_case = r#"{
      "grid":[1,1,1],"block":[8,1,1],
      "bufs":{"a":{"f32":[1,2,3,4,5,6,7,8]},"b":{"f32":[10,20,30,40,50,60,70,80]},"c":{"zeros":32}},
      "params":[{"buf":"a"},{"buf":"b"},{"buf":"c"}],
      "check":{"buf":"c","f32":[11.0],"max_ulp":0}
    }"#;
    let (ok_part, out_part, _) = run_cli(
        &[
            "eval",
            vec_add.to_str().expect("path"),
            "--case-json",
            partial_case,
            "--g13",
        ],
        None,
    );
    assert!(!ok_part, "partial check array must be rejected: {out_part}");
    assert!(out_part.contains("\"stage\":\"case\""), "{out_part}");

    // CR-04: Static global initializers MUST survive case buffer initialization.
    let static_kir = "\
kir 1
kernel read_static 0 0 8
param out i64 0 8
data global init 0 4 4 2a000000
block ^0
  %0:i64 = const 0x0
  %1:ptr.param = address %0
  %2:i64 = load gpu relaxed %1
  %3:ptr.global = address %0
  %4:i32 = load gpu relaxed %3
  %5:ptr.global = address %2
  = store gpu relaxed %5 %4
  ret
end
";
    let static_case = r#"{
      "grid":[1,1,1],"block":[1,1,1],
      "bufs":{"out":{"zeros":4}},
      "params":[{"buf":"out"}],
      "check":{"buf":"out","u32":[42],"max_ulp":0}
    }"#;
    let (ok_stat, out_stat, _) = run_cli(
        &["eval", "-", "--case-json", static_case, "--interp-only"],
        Some(static_kir),
    );
    assert!(
        ok_stat,
        "static global init must survive case buffers: {out_stat}"
    );

    // CR-05: Large 64-bit integer parameters preserve exact low bits (`2^53 + 1`), and `2^64`
    // is rejected instead of saturating.
    let u64_kir = "\
kir 1
kernel low32 0 0 16
param out i64 0 8
param val i64 8 8
block ^0
  %0:i64 = const 0x0
  %1:ptr.param = address %0
  %2:i64 = load gpu relaxed %1
  %3:i64 = const 0x8
  %4:ptr.param = address %3
  %5:i64 = load gpu relaxed %4
  %6:i32 = cvt false false false rne false false %5
  %7:ptr.global = address %2
  = store gpu relaxed %7 %6
  ret
end
";
    let u64_case_ok = r#"{
      "grid":[1,1,1],"block":[1,1,1],
      "bufs":{"out":{"zeros":4}},
      "params":[{"buf":"out"},{"u64":9007199254740993}],
      "check":{"buf":"out","u32":[1],"max_ulp":0}
    }"#;
    let (ok_u64, out_u64, _) = run_cli(
        &["eval", "-", "--case-json", u64_case_ok, "--interp-only"],
        Some(u64_kir),
    );
    assert!(
        ok_u64,
        "9007199254740993 must preserve low bit 1: {out_u64}"
    );

    for bad_u64 in [
        "18446744073709551616",
        "9007199254740993.0",
        "9007199254740993e0",
    ] {
        let u64_case_bad = format!(
            r#"{{"grid":[1,1,1],"block":[1,1,1],"bufs":{{"out":{{"zeros":4}}}},"params":[{{"buf":"out"}},{{"u64":{bad_u64}}}],"check":{{"buf":"out","u32":[0],"max_ulp":0}}}}"#
        );
        let (ok_bad, out_bad, _) = run_cli(
            &["eval", "-", "--case-json", &u64_case_bad, "--interp-only"],
            Some(u64_kir),
        );
        assert!(
            !ok_bad,
            "{bad_u64} must be rejected by exact u64 parser: {out_bad}"
        );
        assert!(
            out_bad.contains("expected exact integer token for u64"),
            "{out_bad}"
        );
    }

    // CR-06: Multi-module evolve preserves selected kernel identity even when kernel indices differ.
    let helper_body = "\
kernel helper 0 0 8
param out i64 0 8
block ^0
  ret
end
";
    let saxpy_body = saxpy_src.strip_prefix("kir 1\n").unwrap_or(&saxpy_src);
    let seed_a_src = format!("kir 1\n{saxpy_body}\n{helper_body}");
    let seed_b_src = format!("kir 1\n{helper_body}\n{saxpy_body}");
    let tmp = std::env::temp_dir().join(format!("fabimacptx_cr06_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).expect("mkdir");
    std::fs::write(tmp.join("seed_a.kir"), seed_a_src).expect("write seed_a");
    std::fs::write(tmp.join("seed_b.kir"), seed_b_src).expect("write seed_b");
    let (ok_ev, out_ev, _) = run_cli(
        &[
            "evolve",
            tmp.to_str().expect("path"),
            "--kernel",
            "saxpy",
            "--case",
            saxpy_case.to_str().expect("path"),
            "--gens",
            "3",
            "--pop",
            "6",
            "--islands",
            "2",
            "--seed",
            "7",
            "--g13",
        ],
        None,
    );
    let _ = std::fs::remove_dir_all(&tmp);
    assert!(ok_ev, "multi-module evolve failed: {out_ev}");
    assert!(!out_ev.contains("\"kernel\":"), "{out_ev}");

    // CR-08: Nonfinite mismatch (`+inf`) MUST emit valid JSON (quoted `"inf"`, not bare `inf`).
    let inf_case = r#"{
      "grid":[1,1,1],"block":[1,1,1],
      "bufs":{"a":{"f32":[3.4e38]},"b":{"f32":[3.4e38]},"c":{"zeros":4}},
      "params":[{"buf":"a"},{"buf":"b"},{"buf":"c"}],
      "check":{"buf":"c","f32":[0.0],"max_ulp":0}
    }"#;
    let (ok_inf, out_inf, _) = run_cli(
        &[
            "eval",
            vec_add.to_str().expect("path"),
            "--case-json",
            inf_case,
            "--interp-only",
        ],
        None,
    );
    assert!(!ok_inf, "inf mismatch should fail check: {out_inf}");
    assert!(out_inf.contains("\"got\":\"inf\""), "{out_inf}");
    assert!(!out_inf.contains("\"got\":inf"), "{out_inf}");
}

#[test]
fn maximum_ulp_does_not_hide_integer_mismatch() {
    let path = examples_dir().join("vec_add.kir");
    let case = r#"{"bufs":{"a":{"f32":[1]},"b":{"f32":[1]},"c":{"zeros":4}},"params":[{"buf":"a"},{"buf":"b"},{"buf":"c"}],"check":{"buf":"c","u32":[0],"max_ulp":4294967295}}"#;
    let (ok, out, _) = run_cli(
        &[
            "eval",
            path.to_str().expect("path"),
            "--case-json",
            case,
            "--interp-only",
        ],
        None,
    );
    assert!(!ok && out.contains(r#""got_hex":"40000000""#), "{out}");
}

#[test]
fn extra_input_store_cannot_pass_a_named_output_check() {
    let path = examples_dir().join("vec_add.kir");
    let case_path = examples_dir().join("vec_add.case.json");
    let case = case_path.to_str().expect("case");
    let original = path.to_str().expect("path");
    let bad = std::fs::read_to_string(original)
        .expect("read")
        .replace("  ret", "  = store gpu relaxed %17 %22\n  ret");
    let dir = std::env::temp_dir().join(format!("fabi-store-{}", std::process::id()));
    std::fs::create_dir(&dir).expect("test directory");
    let bad_path = dir.join("bad.kir");
    std::fs::write(&bad_path, &bad).expect("write fixture");
    let changed = bad_path.to_str().expect("bad path");
    let (ok, out, _) = run_cli(&["eval", changed, "--case", case, "--g13"], None);
    assert!(!ok && out.contains(r#""buf":"a""#), "{out}");
    let (ok, out, _) = run_cli(&["diff", original, changed, "--case", case, "--g13"], None);
    assert!(
        !ok && out.contains(r#""equiv":false"#) && out.contains(r#""mismatches":8"#),
        "{out}"
    );
    let (ok, out, _) = run_cli(&["evolve", changed, "--case", case, "--g13"], None);
    assert!(!ok && out.contains("baseline seed failed"), "{out}");
    let line = format!("{{\"id\":\"stray\",\"src\":{bad:?}}}\n");
    let (_, out, _) = run_cli(&["batch", "-", "--case", case, "--g13"], Some(&line));
    assert!(
        out.contains(r#""valid":0"#) && out.contains(r#""interp":1"#),
        "{out}"
    );
    let archive_path = dir.join("archive");
    let archive = archive_path.to_str().expect("archive");
    let (ok, out, _) = run_cli(
        &[
            "archive", "init", archive, "--seed", original, "--case", case, "--g13",
        ],
        None,
    );
    assert!(ok, "{out}");
    let (_, out, _) = run_cli(&["archive", "ingest", archive, "-", "--g13"], Some(&line));
    assert!(
        out.contains(r#""accepted":0"#) && out.contains(r#""interp":1"#),
        "{out}"
    );
    std::fs::remove_dir_all(dir).expect("clean test directory");
}

#[test]
fn ambiguous_arguments_and_incompatible_buffer_roles_fail_before_execution() {
    let src = "kir 1\nkernel sample 0 0 8\nparam x f32 0 8\nblock ^0\n  ret\nend\n";
    for (arg, message) in [
        (r#"{"buf":"a","u64":0}"#, "single argument"),
        (r#"{"buf":"a"}"#, "global buffer pointer"),
    ] {
        let case = format!(r#"{{"bufs":{{"a":{{"zeros":4}}}},"params":[{arg}]}}"#);
        let (ok, out, _) = run_cli(
            &["eval", "-", "--interp-only", "--case-json", &case],
            Some(src),
        );
        assert!(!ok && out.contains(message), "{out}");
    }
}

#[test]
fn tier_selection_respects_overrides_and_reports_costs() {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../benchmarks/optimization");
    let file = path.join("products.kir");
    let case = path.join("products.case.json");
    let eval = |flags: &[&str]| {
        let mut args = vec![
            "eval",
            file.to_str().expect("path"),
            "--case",
            case.to_str().expect("case"),
            "--g13",
        ];
        args.extend_from_slice(flags);
        let (ok, text, _) = run_cli(&args, None);
        assert!(ok, "{text}");
        assert!(text.contains(r#""sim_ulp":0"#));
        let val = kir_eval::json::parse(&text).expect("valid JSON");
        val.as_obj().expect("metrics").clone()
    };
    let o2 = eval(&["--O2", "--fp", "strict"]);
    let o3 = eval(&["--fp", "strict", "--O3"]);
    assert_eq!(o3["sched"].as_str().expect("sched"), "min_reg");
    assert!(o3["est_cyc"].as_u64().expect("cycles") < o2["est_cyc"].as_u64().expect("cycles"));
    assert_eq!(o3["reg_grp"].as_u64(), o2["reg_grp"].as_u64());
    assert!(o3.contains_key("schedules"));
    for sb in ["rr8", "batch0", "dual2"] {
        let fixed = eval(&["--sb", sb, "--sched", "crit", "--O3", "--fp", "strict"]);
        assert_eq!(fixed["sb"].as_str().expect("policy"), sb);
        assert!(!fixed.contains_key("schedules"));
        if sb == "rr8" {
            assert_eq!(fixed["hash"].as_str(), o2["hash"].as_str());
        }
    }
    assert_eq!(eval(&["--O1"])["sched"].as_str().expect("order"), "order");
    for cmd in ["eval", "diff", "batch"] {
        let (ok, text, _) = run_cli(&[cmd, "--O1", "--O3"], None);
        assert!(
            !ok && text.contains("conflicting optimization levels"),
            "{text}"
        );
    }
}

#[test]
fn o3_memory_reuse_survives_schedule_override_and_respects_effects() {
    let source = include_str!("../../../examples/kir/vec_add.kir");
    let case = examples_dir().join("vec_add.case.json");
    // Make both loads access a and vary only the intervening effect.
    let duplicate = source.replace("load gpu relaxed %20", "load gpu relaxed %17");
    let eval = |src: &str, flags: &[&str]| {
        let mut args = vec!["eval", "-", "--g13", "--fp", "strict", "--O3"];
        args.extend_from_slice(flags);
        run_cli(&args, Some(src))
    };
    let (ok, text, _) = eval(&duplicate, &["--sched", "crit"]);
    assert!(ok && text.contains(r#""loads_reused":1"#), "{text}");
    let barrier = duplicate.replace(
        "  %21:",
        "  %40:i32 = const 0x0\n  = barrier sync false true %40\n  %21:",
    );
    let (ok, text, _) = eval(&barrier, &[]);
    assert!(ok && text.contains(r#""loads_reused":0"#), "{text}");
    let volatile = duplicate.replace("load gpu relaxed %17", "load gpu volatile %17");
    assert!(eval(&volatile, &[]).0);
    let unchanged = source
        .replace("  %22:", "  %40:f32 = load gpu relaxed %17\n  %22:")
        .replace("false %18 %21", "false %40 %21");
    let (ok, text, _) = eval(&unchanged, &["--case", case.to_str().expect("case")]);
    assert!(
        ok && text.contains(r#""sim_ulp":0"#) && text.contains(r#""loads_reused":1"#),
        "{text}"
    );
}

#[test]
fn cpu_output_hex_requires_opt_in_and_returns_full_dynamic_arena() {
    let source = r#".version 8.0
.target sm_80
.address_size 64
.entry write(.param .u64 dst) {
    .reg .b64 %ptr;
    .reg .b32 %v;
    ld.param.u64 %ptr,[dst];
    mov.u32 %v,0x12345678;
    st.global.u32 [%ptr],%v;
    ret;
}"#;
    let case = r#"{"bufs":{"a":{"u32":[7]},"z":{"zeros":4}},"params":[{"buf":"z"}]}"#;
    let (ok, output, _) = run_cli(&["eval", "-", "--case-json", case], Some(source));
    assert!(ok && !output.contains("cpu_output_hex"), "{output}");
    let (ok, output, _) = run_cli(&["eval", "-", "--cpu-output-hex"], Some(source));
    assert!(!ok && output.contains("requires a case"), "{output}");
    let (ok, output, _) = run_cli(
        &[
            "eval",
            "-",
            "--interp-only",
            "--case-json",
            case,
            "--device-output-hex",
        ],
        Some(source),
    );
    assert!(
        !ok && output.contains("requires a simulated or live case"),
        "{output}"
    );
    let (ok, output, _) = run_cli(
        &[
            "eval",
            "-",
            "--case-json",
            case,
            "--g13",
            "--O3",
            "--device-output-hex",
        ],
        Some(source),
    );
    let sim = format!(r#""sim_output_hex":"07000000{}78563412""#, "00".repeat(252));
    assert!(ok && output.contains(&sim), "{output}");
    assert!(!output.contains("cpu_output_hex") && !output.contains("live_output_hex"));
    for flag in ["--interp-only", "--O1", "--O2", "--O3"] {
        let (ok, output, _) = run_cli(
            &[
                "eval",
                "-",
                "--case-json",
                case,
                "--g13",
                flag,
                "--cpu-output-hex",
            ],
            Some(source),
        );
        let expected = format!(r#""cpu_output_hex":"07000000{}78563412""#, "00".repeat(252));
        assert!(ok && output.contains(&expected), "{output}");
    }
}

#[test]
fn eval_rejects_changed_silicon_before_live_setup() {
    let source = examples_dir().join("vec_add.kir");
    let case = examples_dir().join("vec_add.case.json");
    let args = [
        "eval",
        source.to_str().expect("source"),
        "--case",
        case.to_str().expect("case"),
        "--g13",
    ];
    let (ok, output, _) = run_cli(&[&args[..], &["--hex"]].concat(), None);
    assert!(ok, "{output}");
    let hex = output
        .split_once("\"si_hex\":\"")
        .expect("shader")
        .1
        .split('"')
        .next()
        .expect("hex");
    let mut bytes = (0..hex.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&hex[i..i + 2], 16).expect("byte"))
        .collect::<Vec<_>>();
    let path = std::env::temp_dir().join(format!("fabi-si-{}.bin", std::process::id()));
    std::fs::write(&path, &bytes).expect("write pin");
    let pinned = [&args[..], &["--require-si", path.to_str().expect("path")]].concat();
    assert!(run_cli(&pinned, None).0);
    let (_, bindings) = output.split_once("\"bindings\":").expect("launch layout");
    let bindings = bindings.trim().strip_suffix('}').expect("outer object");
    assert!(
        run_cli(
            &[&pinned[..], &["--require-bindings", bindings]].concat(),
            None
        )
        .0
    );
    let changed = bindings.replace("\"module_arena\":false", "\"module_arena\":true");
    let (ok, rejected, _) = run_cli(
        &[&pinned[..], &["--require-bindings", &changed, "--live"]].concat(),
        None,
    );
    assert!(
        !ok && rejected.contains("\"stage\":\"bindings\""),
        "{rejected}"
    );
    bytes[0] ^= 1;
    std::fs::write(&path, bytes).expect("change pin");
    let (ok, output, _) = run_cli(&[&pinned[..], &["--live"]].concat(), None);
    std::fs::remove_file(path).expect("cleanup");
    assert!(!ok && output.contains("\"stage\":\"silicon\""), "{output}");
}

#[test]
fn indirect_bindings_pin_parameter_bytes_and_scratch_before_device_setup() {
    let source = r#".version 8.0
.target sm_80
.address_size 64
.visible .entry t(.param .u64 dst, .param .u32 value) {
    .shared .align 4 .b8 buf[34304];
    .reg .b64 %ptr;
    .reg .b32 %v;
    ld.param.u32 %v,[value];
    st.shared.u32 [buf+34000],%v;
    bar.sync 0;
    ld.shared.u32 %v,[buf+34000];
    ld.param.u64 %ptr,[dst];
    st.global.u32 [%ptr],%v;
    ret;
}"#;
    let case = r#"{"bufs":{"z":{"zeros":4}},"params":[{"buf":"z"},{"u32":19}],"check":{"buf":"z","u32":[19]}}"#;
    let args = ["eval", "-", "--g13", "--case-json", case];
    let (ok, output, _) = run_cli(&[&args[..], &["--hex"]].concat(), Some(source));
    assert!(ok, "{output}");
    let (_, bindings) = output.split_once("\"bindings\":").expect("launch layout");
    let bindings = bindings.trim().strip_suffix('}').expect("outer object");
    assert!(
        bindings.contains(r#""param_hex":"000000000000000013000000""#),
        "{bindings}"
    );
    assert!(bindings.contains(r#""cta_stride":34304"#), "{bindings}");
    assert!(
        run_cli(
            &[&args[..], &["--require-bindings", bindings]].concat(),
            Some(source)
        )
        .0
    );
    for changed in [
        bindings.replace("13000000\"", "14000000\""),
        bindings.replace("34304", "34048"),
        bindings.replace("scratch_stride", "wrong_stride"),
        bindings.replace("arena_bytes", "wrong_size"),
    ] {
        let (ok, rejected, _) = run_cli(
            &[&args[..], &["--require-bindings", &changed, "--live"]].concat(),
            Some(source),
        );
        assert!(
            !ok && rejected.contains(r#""stage":"bindings""#),
            "{rejected}"
        );
    }
}

#[test]
fn air_lower_check_eval_and_diff_share_the_frontend() {
    let source = include_str!("../../../examples/air/pointwise.ll");
    let (ok, lowered, err) = run_cli(&["lower", "-"], Some(source));
    assert!(ok, "{err}");
    assert_eq!(lowered.matches("\nkernel ").count(), 2);
    let ex = examples_dir();
    let air = ex.join("../air/pointwise.ll");
    let air = air.to_str().expect("path");
    let (ok, out, _) = run_cli(&["check", air], None);
    assert!(ok && out.contains(r#""in":"air""#), "{out}");
    let (ok, out, _) = run_cli(
        &[
            "eval",
            air,
            "--kernel",
            "saxpy",
            "--case",
            ex.join("../air/saxpy.case.json").to_str().expect("path"),
            "--g13",
            "--O3",
            "--fp",
            "strict",
        ],
        None,
    );
    assert!(
        ok && out.contains(r#""sim_ok":true"#) && out.contains(r#""sim_ulp":0"#),
        "{out}"
    );
    let (ok, out, _) = run_cli(
        &[
            "diff",
            air,
            ex.join("vec_add.kir").to_str().expect("path"),
            "--case",
            ex.join("vec_add.case.json").to_str().expect("path"),
            "--g13",
            "--O3",
        ],
        None,
    );
    assert!(ok && out.contains(r#""equiv":true"#), "{out}");
    let (ok, out, err) = run_cli(
        &["lower", "-"],
        Some(&source.replace("air.fma.f32", "unsupported")),
    );
    assert!(
        !ok && out.is_empty() && err.contains(r#""stage":"air""#),
        "{err}"
    );
}

#[test]
fn requirements_emits_deterministic_decisions_and_fails_closed() {
    use kir_eval::json::parse;
    let kernel = include_str!("../../../examples/kir/logical_warps.kir");
    let args = [
        "requirements",
        "-",
        "--target",
        "wave64-model",
        "--case-json",
        r#"{"block":[8,8,1]}"#,
    ];
    let (ok, out, _) = run_cli(&args, Some(kernel));
    assert!(ok, "{out}");
    assert_eq!(out, run_cli(&args, Some(kernel)).1);
    let parsed = parse(&out).expect("valid JSON");
    let obj = parsed.as_obj().expect("object");
    assert_eq!(obj["logical_width"].as_u32(), Ok(32));
    assert_eq!(obj["physical_width"].as_u32(), Ok(64));
    let ops = obj["operations"].as_arr().expect("operations");
    let emulated: Vec<_> = ops
        .iter()
        .filter_map(|v| v.as_obj().ok()?.get("strategy")?.as_str().ok())
        .collect();
    assert_eq!(
        emulated,
        ["lane_modulo_32", "select_ballot_half", "rebase_broadcast"]
    );

    let split = include_str!("../../../examples/ptx/split_warp_barrier.ptx");
    let (ok, out, _) = run_cli(&["requirements", "-", "--g13"], Some(split));
    assert!(!ok && out.contains("same-site warp barrier"), "{out}");
    parse(&out).expect("rejection is JSON");
    // The profile is conservative. Actual G13 evaluation checks the PCs
    // reached on this launch, independently of the optional static report.
    let case = include_str!("../../../examples/ptx/split_warp_barrier.case.json");
    let mut eval = vec!["eval", "-", "--g13", "--case-json", case];
    let (ok, out, _) = run_cli(&eval, Some(split));
    assert!(
        !ok && out.contains("sim_diff") && out.contains("rendezvous"),
        "{out}"
    );
    eval.push("--interp-only");
    let (ok, out, _) = run_cli(&eval, Some(split));
    assert!(ok && out.contains("\"mismatches\":0"), "{out}");
    let multi = include_str!("../../../benchmarks/cuda/workloads/scaling.kir");
    for extra in [
        vec![],
        vec!["--kernel", "missing"],
        vec!["--target", "unknown"],
    ] {
        let mut flags = vec!["requirements", "-"];
        flags.extend(extra);
        assert!(!run_cli(&flags, Some(multi)).0);
    }
    let (ok, out, _) = run_cli(
        &["requirements", "-", "--kernel", "row_sum", "--g13"],
        Some(multi),
    );
    assert!(ok && out.contains("\"kernel\":\"row_sum\""), "{out}");
    parse(&out).expect("multi-entry selection is JSON");
}

#[test]
fn wave64_separates_arithmetic_from_offline_engine_selection() {
    use kir_eval::json::{Val, parse};
    let src = include_str!("../../../examples/kir/logical_warps.kir");
    let case = r#"{"block":[33,1,1],"bufs":{"out":{"u32_fill":[0,33]}},"params":[{"buf":"out"}]}"#;
    for (profile, supported) in [("wave64-model", false), ("wave64-sim", true)] {
        let (ok, out, _) = run_cli(
            &[
                "requirements",
                "-",
                "--g13",
                "--target",
                profile,
                "--case-json",
                case,
            ],
            Some(src),
        );
        assert_eq!(ok, supported, "{out}");
    }
    for (flag, mode, checked) in [("--compare-g13", "ptx", true), ("--g13", "g13", false)] {
        let (ok, out, _) = run_cli(
            &["wave64", "-", "--case-json", case, flag, "--output-hex"],
            Some(src),
        );
        assert!(ok, "{out}");
        let parsed = parse(&out).expect("wave64 JSON");
        let obj = parsed.as_obj().expect("object");
        assert_eq!(obj["target"].as_str(), Ok("wave64-sim"));
        assert_eq!(obj["mode"].as_str(), Ok(mode));
        assert_eq!(obj["reference_exact"], Val::Bool(true));
        assert_eq!(obj["g13_checked"], Val::Bool(checked));
        assert_eq!(obj["partial_waves"].as_u32(), Ok(1));
        let hex = obj["wave64_output_hex"].as_str().expect("hex");
        assert_eq!(
            hex.len(),
            2 * obj["arena_bytes"].as_u32().expect("bytes") as usize
        );
        assert!(hex[32 * 8..].starts_with("40000000"));
    }
    for flags in [
        vec!["wave64", "-"],
        vec!["wave64", "-", "--case-json", case, "--live"],
    ] {
        let (ok, out, _) = run_cli(&flags, None);
        assert!(!ok && out.contains(r#""stage":"args""#), "{out}");
    }
    let (ok, out, _) = run_cli(
        &["wave64", "-", "--case-json", case],
        Some(&src.replace("special tid.y", "special reserved_smem_offset_0")),
    );
    assert!(
        !ok && out.contains(r#""stage":"wave64_requirements""#),
        "{out}"
    );
}
