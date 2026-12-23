// SPDX-License-Identifier: MIT OR Apache-2.0
//! Offline wave64 comparison with no hardware path.
use super::{
    err_json, escape, eval_failure, hex_encode, load_case_opt, parse_module_auto, read_program,
    select_kernel,
};
use kir_eval::{FloatMode, evaluate_wave64};
use std::process::ExitCode;

const USAGE: &str = "usage: fabimacptx wave64 <in|-> [--kernel NAME] (--case FILE|--case-json JSON) [--g13] [--compare-g13] [--output-hex]";

pub fn run(args: &[String]) -> ExitCode {
    let fail = |stage: &str, message: &str| {
        println!("{}", err_json(stage, message));
        ExitCode::FAILURE
    };
    let mut args = args.iter().map(String::as_str);
    let Some(path) = args.next() else {
        return fail("args", USAGE);
    };
    let (mut entry, mut case_file, mut inline) = (None, None, None);
    let (mut g13, mut compare, mut output) = (false, false, false);
    while let Some(flag) = args.next() {
        match flag {
            "--kernel" if entry.is_none() => {
                let Some(name) = args.next() else {
                    return fail("args", USAGE);
                };
                entry = Some(name);
            }
            "--case" if case_file.is_none() && inline.is_none() => case_file = args.next(),
            "--case-json" if case_file.is_none() && inline.is_none() => inline = args.next(),
            "--g13" => g13 = true,
            "--compare-g13" => compare = true,
            "--output-hex" => output = true,
            _ => return fail("args", USAGE),
        }
    }
    let case = match load_case_opt(case_file, inline) {
        Ok(Some(c)) => c,
        Ok(None) => return fail("args", USAGE),
        Err(e) => return fail("case", &e),
    };
    let source = match read_program(path) {
        Ok(s) => s,
        Err(e) => return fail("read", &e),
    };
    let (module, fmt) = match parse_module_auto(&source) {
        Ok(m) => m,
        Err((stage, e)) => return fail(stage, &e),
    };
    if module.kernels.len() > 1 && entry.is_none() {
        return fail("args", "select an entry with --kernel NAME");
    }
    let kernel = match select_kernel(&module, entry) {
        Ok(k) => k,
        Err(e) => return fail("kernel", &e),
    };
    let (mode, label) = if g13 {
        (FloatMode::G13, "g13")
    } else {
        (FloatMode::Ptx, "ptx")
    };
    let result = match evaluate_wave64(&module, entry, &case, mode, compare) {
        Ok(result) => result,
        Err(e) => return eval_failure(e, &kernel.name, label),
    };
    let s = result.stats;
    let mut bytes = if output {
        format!(
            r#","wave64_output_hex":"{}","globals_hex":"{}""#,
            hex_encode(&result.output),
            hex_encode(&result.globals)
        )
    } else {
        String::new()
    };
    if !result.messages.is_empty() {
        let records = result
            .messages
            .iter()
            .map(|line| escape(line))
            .collect::<Vec<_>>()
            .join(",");
        bytes.push_str(&format!(r#","printf":[{records}]"#));
    }
    println!(
        concat!(
            r#"{{"ok":true,"kernel":{},"in":"{}","mode":"{}","target":"wave64-sim","#,
            r#""reference_exact":true,"g13_checked":{},"arena_bytes":{},"global_bytes":{},"waves":{},"partial_waves":{},"#,
            r#""instructions_issued":{},"divergent_branches":{},"votes":{},"shuffles":{},"reductions":{},"#,
            r#""matches":{},"warp_barriers":{},"workgroup_barriers":{},"#,
            r#""texture_samples":{},"surface_addresses":{},"#,
            r#""volatile_accesses":{},"ordered_accesses":{},"fences":{},"shared_bytes":{}{}}}"#
        ),
        escape(&kernel.name),
        fmt,
        label,
        result.g13_checked,
        result.output.len(),
        result.globals.len(),
        s.waves,
        s.partial_waves,
        s.issues,
        s.divergent_branches,
        s.votes,
        s.shuffles,
        s.reductions,
        s.matches,
        s.warp_barriers,
        s.workgroup_barriers,
        s.texture_samples,
        s.surface_addresses,
        s.volatile_accesses,
        s.ordered_accesses,
        s.fences,
        s.shared_bytes,
        bytes
    );
    ExitCode::SUCCESS
}
