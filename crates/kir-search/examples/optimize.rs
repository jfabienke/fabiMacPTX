// SPDX-License-Identifier: MIT OR Apache-2.0
//! Build a native kernel, search offline, then re-evaluate the winner.
use kir::builder::KernelBuilder;
use kir_eval::{FloatMode, OptLevel, evaluate_with_launch, load_case};
use kir_search::{SearchOptions, Seed, evolve};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut k = KernelBuilder::new("vec_add");
    let a = k.input::<f32>("a");
    let b = k.input::<f32>("b");
    let c = k.inout::<f32>("c");
    let i = k.global_id_x_i32();
    let x = k.load(a, i);
    let y = k.load(b, i);
    let sum = k.add(x, y);
    k.store(c, i, sum);
    let program = k.finish()?;

    let case = load_case(include_str!("../../../examples/kir/vec_add.case.json"))?;
    let seed = Seed::new("native", program.module().clone(), Some("vec_add"))?;
    let options = SearchOptions {
        generations: 4,
        population: 10,
        seed: 7,
        ..Default::default()
    };
    let report = evolve(&[seed], &case, options)?;
    let winner = report.elites.first().ok_or("no validated elites")?;
    let baseline = report
        .baseline
        .cpu_global
        .as_deref()
        .ok_or("missing baseline")?;
    let mut launch = case.launch();
    launch.grid = winner.grid;
    launch.block = winner.block;
    let replay = evaluate_with_launch(
        &winner.genome.module,
        Some(&winner.genome.kernel_name),
        &case,
        launch,
        FloatMode::G13,
        OptLevel::Custom(winner.genome.tune),
        Some(baseline),
    )?;
    assert_eq!(replay.metrics.code_hash, winner.metrics.code_hash);
    println!(
        "{} evaluated, {} valid, {} distinct binaries, winner {} bytes, {} simulator ULP",
        report.total_evals,
        report.valid_evals,
        report.unique,
        replay.metrics.si_bytes,
        replay.simulation.max_ulp
    );
    Ok(())
}
