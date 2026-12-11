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
    cmd.args(args).stdout(Stdio::piped()).stderr(Stdio::piped());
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

    // 3. shared_reverse.kir: CPU interp with CTA shared memory + barrier
    let (ok, out, _) = run_cli(
        &[
            "eval",
            ex.join("shared_reverse.kir").to_str().expect("path"),
            "--case",
            ex.join("shared_reverse.case.json").to_str().expect("path"),
            "--g13",
            "--interp-only",
        ],
        None,
    );
    assert!(ok, "shared_reverse eval failed: {out}");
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
    assert!(
        diff_out.contains("\"delta\":{\"si_b\":0,\"gprs\":0,\"est_cyc\":0,\"stall_cyc\":0}"),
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

    // Negative test 3: live-bench refuses cleanly in default offline build
    let (ok, live, _) = run_cli(&["live-bench"], None);
    assert!(!ok);
    assert!(live.contains("\"stage\":\"live\""), "{live}");
}
