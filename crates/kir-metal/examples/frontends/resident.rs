// SPDX-License-Identifier: MIT OR Apache-2.0
//! Benchmark-only, fixed launches. The Objective-C adapter's pins are separate.
#[path = "../../src/mac/hash.rs"]
mod hash;
use agx_iogpu::resident::ResidentSession;
use agx_iogpu::transport::{LiveKernelInput, TransportError};
use kir_eval::{ArenaArg, Compiler, Launch, OptLevel, json::hex_encode};
use std::io::Read;
use std::time::Instant;

const PINS: &str = include_str!("../../../../benchmarks/cuda/results/resident-frontends.sha256");

const ROW_PINS: &str = include_str!("../../../../benchmarks/cuda/results/row-plan.sha256");

fn digest(data: &[u8]) -> Result<String, String> {
    Ok(hex_encode(&hash::sha256(data)?))
}

pub(super) fn run(
    args: &[String],
    source: &str,
    launch: Launch,
    len: usize,
    bindings: [ArenaArg; 4],
    opt: OptLevel,
) -> Result<(), String> {
    let (count, reps) = match args.get(9..).ok_or("missing resident arguments")? {
        [] => (0, 0),
        [flag, width, reps] if flag == "--live" && width == "2" && reps == "3" => (2, 3),
        [flag, width, reps] if flag == "--live" && width == "8" && reps == "15" => (8, 15),
        _ => return Err("expected offline qualification or a reviewed --live group".into()),
    };
    if len > 16 * 1024 * 1024 {
        return Err("oversized fixture".into());
    }
    let mut bytes = Vec::new();
    std::io::stdin()
        .take((len * 2 + 1) as u64)
        .read_to_end(&mut bytes)
        .map_err(|e| e.to_string())?;
    if bytes.len() != len * 2 {
        return Err("expected full input and reference".into());
    }
    let expected = bytes.split_off(len);
    let ArenaArg::Offset(z) = bindings[2] else {
        return Err("missing Z".into());
    };
    let prefix = z.checked_sub(256).ok_or("missing Z guard")?;
    if bytes[..z] != expected[..z] || bytes[len - 256..] != expected[len - 256..] {
        return Err("unreviewed modification outside Z".into());
    }
    let entry = &args[1];
    let compiler = Compiler::default();
    let module = compiler.parse(source).map_err(|e| e.to_string())?;
    let planned = args[8] == "plan-resident";
    let (launch, m, u) = super::compile(
        &compiler,
        &module,
        entry,
        (launch, len),
        &bindings,
        opt,
        planned,
    )?;
    if u.1 != [0, 8, 16]
        || u.2.is_some()
        || launch.block != [256, 1, 1]
        || launch.grid[1..] != [1, 1]
    {
        return Err("unexpected resident layout".into());
    }
    // Same fields as fingerprints() in benchmarks/cuda/resident_frontends.py.
    let mut fields = args[1..8].to_vec();
    fields.extend([
        digest(source.as_bytes())?,
        digest(&bytes)?,
        digest(&expected)?,
        digest(&m.silicon.code)?,
        hex_encode(&m.silicon.usc_descriptor),
        hex_encode(&u.0),
    ]);
    let pins = if planned {
        fields.push(launch.grid[0].to_string());
        ROW_PINS
    } else {
        PINS
    };
    let pin = digest(fields.join(" ").as_bytes())?;
    if !pins
        .lines()
        .any(|line| line.split_ascii_whitespace().nth(2) == Some(pin.as_str()))
    {
        return Err("unreviewed resident launch".into());
    }
    let b = agx_codegen::access::prove_xyz_access(
        &m.tier1_binary,
        &m.silicon,
        &u.0,
        launch.grid[0],
        256,
    )
    .ok_or("unproven access")?;
    let bounds = [b.read_x, b.read_y, b.write_z];
    let [ArenaArg::Offset(x), ArenaArg::Offset(y), _, _] = bindings else {
        return Err("missing inputs".into());
    };
    if !b.fits([y - x - 512, z - y - 512, len - z - 256].map(|v| v as u64)) {
        return Err("access exceeds binding".into());
    }
    let mut group_ns = Vec::new();
    let mut gpu_ns = Vec::new();
    if count != 0 {
        if std::env::var("FABIMACPTX_HOST_ALLOW").as_deref() != Ok("Mac13,2")
            || std::env::var("FABIMACPTX_LIVE_GO").as_deref() != Ok("1")
        {
            return Err("live opt-ins for the dedicated Mac13,2 required".into());
        }
        let job = LiveKernelInput {
            id: entry.clone(),
            binary: m.silicon,
            grid: launch.grid,
            block: launch.block,
            uniform_template: u.0,
            rebase_offsets: u.1,
            module_arena: None,
        };
        let check = move |output: &[u8]| {
            if output != &expected[prefix..] {
                return Err(TransportError::VerificationFailed(
                    "wrong guarded output".into(),
                ));
            }
            Ok(())
        };
        let (mut session, _) =
            ResidentSession::native_batch(job, &m.tier1_binary, bytes.into(), prefix, check, count)
                .map_err(|e| e.to_string())?;
        // The worker verifies X/Y, every Z slot and guards before returning.
        for rep in 0..=reps {
            let start = Instant::now();
            let (completion, output) = session.dispatch_mapped(count).map_err(|e| e.to_string())?;
            let elapsed = start.elapsed().as_nanos();
            if completion.dispatches != count
                || output.len() != len - prefix
                || completion.gpu_ns == 0
            {
                return Err("invalid resident completion".into());
            }
            if rep > 0 {
                group_ns.push(elapsed);
                gpu_ns.push(completion.gpu_ns);
            }
        }
        session.close().map_err(|e| e.to_string())?;
    }
    let groups = launch.grid[0];
    println!(
        r#"{{"groups":{groups},"verified":true,"bounds":{bounds:?},"count":{count},"group_ns":{group_ns:?},"gpu_ns":{gpu_ns:?}}}"#
    );
    Ok(())
}
