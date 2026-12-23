// SPDX-License-Identifier: MIT OR Apache-2.0
//! Explain a Core capability comparison without compiling or opening a device.
use super::{err_json, escape, load_case, parse_module_auto, read_program, select_kernel};
use kir::interp::FloatMode;
use kir_eval::capability::{Assessment, Emulation, Support, TargetEnvironment};
use std::fmt::Write as _;
use std::process::ExitCode;

const USAGE: &str = "usage: fabimacptx requirements <in|-> [--kernel NAME] [--target g13|wave64-model|wave64-sim] [--g13] [--case FILE|--case-json JSON]";

pub fn run(args: &[String]) -> ExitCode {
    match inspect(args) {
        Ok((ok, json)) => {
            println!("{json}");
            if ok {
                ExitCode::SUCCESS
            } else {
                ExitCode::FAILURE
            }
        }
        Err((stage, message)) => {
            println!("{}", err_json(stage, &message));
            ExitCode::FAILURE
        }
    }
}

fn inspect(args: &[String]) -> Result<(bool, String), (&'static str, String)> {
    let bad_args = || ("args", USAGE.to_owned());
    let mut args = args.iter().map(String::as_str);
    let path = args.next().ok_or_else(bad_args)?;
    let mut entry = None;
    let mut target = None;
    let mut mode = FloatMode::Ptx;
    let mut launch = None;
    while let Some(flag) = args.next() {
        match flag {
            "--kernel" if entry.is_none() => entry = Some(args.next().ok_or_else(bad_args)?),
            "--g13" => mode = FloatMode::G13,
            "--target" if target.is_none() => {
                target = Some(args.next().ok_or_else(bad_args)?);
            }
            "--case" | "--case-json" if launch.is_none() => {
                let value = args.next().ok_or_else(bad_args)?;
                let file;
                let json = if flag == "--case" {
                    file = std::fs::read_to_string(value).map_err(|e| ("case", e.to_string()))?;
                    &file
                } else {
                    value
                };
                launch = Some(load_case(json).map_err(|e| ("case", e))?.launch());
            }
            _ => return Err(bad_args()),
        }
    }
    let target = match target {
        None | Some("g13") => TargetEnvironment::g13(),
        Some("wave64-model") => TargetEnvironment::wave64_model(),
        Some("wave64-sim") => TargetEnvironment::wave64_simulator(mode),
        _ => return Err(bad_args()),
    };
    let source = read_program(path).map_err(|e| ("read", e))?;
    let (module, fmt) = parse_module_auto(&source)?;
    if module.kernels.len() > 1 && entry.is_none() {
        return Err(("args", "select an entry with --kernel NAME".into()));
    }
    let kernel = select_kernel(&module, entry).map_err(|e| ("kernel", e))?;
    let req = kernel
        .requirements(mode)
        .map_err(|e| ("verify", e.to_string()))?;
    let report = target.assess(&req, launch);
    Ok((report.supported(), render(&report, fmt)))
}

fn mode_name(mode: FloatMode) -> &'static str {
    match mode {
        FloatMode::G13 => "g13",
        FloatMode::Ptx => "ptx",
        _ => "unknown",
    }
}

fn render(report: &Assessment<'_>, fmt: &str) -> String {
    let req = report.requirements;
    let t = report.target;
    let layout = req.kernel().layout;
    let launch = report.launch.map_or_else(
        || "null".into(),
        |l| {
            format!(
                r#"{{"grid":{:?},"block":{:?},"dynamic_shared":{}}}"#,
                l.grid, l.block, l.dynamic_shared
            )
        },
    );
    let mut json = format!(
        concat!(
            r#"{{"ok":{},"stage":"requirements","in":"{}","kernel":{},"mode":"{}","#,
            r#""target":{},"target_fp32":"{}","physical_width":{},"logical_width":{},"#,
            r#""possible_split_barrier":{},"parameter_bytes":{},"grid_size_bytes":{},"local_bytes":{},"#,
            r#""static_shared_bytes":{},"shared_bytes":{},"peak_emulation_words":{},"launch":{},"#,
            r#""limits":{{"threads":{},"parameter_bytes":{},"shared_bytes":{},"emulation_words":{}}},"#,
            r#""issues":[{}],"operations":["#,
        ),
        report.supported(),
        fmt,
        escape(&req.kernel().name),
        mode_name(req.mode()),
        escape(t.name),
        mode_name(t.fp32),
        t.physical_width,
        req.logical_width()
            .map_or_else(|| "null".into(), |w| w.to_string()),
        req.possible_split_barrier().is_some(),
        layout.param,
        report.grid_size_bytes,
        layout.local,
        layout.shared,
        report
            .shared_bytes
            .map_or_else(|| "null".into(), |v| v.to_string()),
        report.peak_emulation_words,
        launch,
        t.max_threads,
        t.max_parameter_bytes,
        t.max_shared_bytes,
        t.emulation_words,
        report
            .issues
            .iter()
            .map(|s| escape(s))
            .collect::<Vec<_>>()
            .join(","),
    );
    for (idx, decision) in report.decisions.iter().enumerate() {
        if idx != 0 {
            json.push(',');
        }
        let r = decision.requirement;
        let op = &r.operation;
        let _ = write!(json, r#"{{"op":{},"inputs":["#, escape(&op.op.to_string()));
        for (i, operand) in op.inputs.iter().enumerate() {
            if i != 0 {
                json.push(',');
            }
            let _ = write!(json, r#"{{"type":"{}""#, operand.ty);
            if let Some(bits) = operand.literal {
                let _ = write!(json, r#","literal":"0x{bits:x}""#);
            }
            json.push('}');
        }
        let _ = write!(
            json,
            r#"],"outputs":[{}],"sites":["#,
            op.outputs
                .iter()
                .map(|ty| escape(&ty.to_string()))
                .collect::<Vec<_>>()
                .join(",")
        );
        for (i, site) in r.sites.iter().enumerate() {
            if i != 0 {
                json.push(',');
            }
            let _ = write!(json, "[{},{}]", site.block, site.instruction);
        }
        json.push_str("],\"support\":");
        match decision.support {
            Support::Native => json.push_str("\"native\""),
            Support::Unsupported(reason) => {
                let _ = write!(json, r#""unsupported","reason":{}"#, escape(reason));
            }
            Support::Emulated(e) => {
                let strategy = match e {
                    Emulation::LaneModulo32 => "lane_modulo_32",
                    Emulation::SelectBallotHalf => "select_ballot_half",
                    Emulation::RebaseBroadcast => "rebase_broadcast",
                    Emulation::LogicalWarpRegister => "logical_warp_register",
                    Emulation::MaskedShuffle => "masked_shuffle",
                    Emulation::MaskedReduction => "masked_reduction",
                    Emulation::MaskedMatch => "masked_match",
                    Emulation::CheckedWarpBarrier => "checked_warp_barrier",
                    Emulation::SerializedMemory => "serialized_memory",
                };
                let _ = write!(
                    json,
                    r#""emulated","strategy":"{strategy}","temporary_words_per_lane":{}"#,
                    e.temporary_words()
                );
            }
        }
        json.push('}');
    }
    json.push_str("]}");
    json
}
