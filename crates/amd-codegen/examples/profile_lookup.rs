// SPDX-License-Identifier: MIT OR Apache-2.0
//! Offline host costs only. Synthetic medians exercise a confirmed choice.
use amd_codegen::compose::{Inputs, Package, Profiles, Route, Sweep};
use amd_isa::AmdTarget;
use kir::interp::{Launch, pack_params};
use std::hint::black_box;
use std::time::Instant;

fn median_ns<T>(count: u32, mut work: impl FnMut() -> T) -> u128 {
    let mut samples = [0; 31];
    black_box(work());
    for elapsed in &mut samples {
        let start = Instant::now();
        for _ in 0..count {
            black_box(work());
        }
        *elapsed = start.elapsed().as_nanos() / u128::from(count);
    }
    samples.sort_unstable();
    samples[15]
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let module: kir::ir::Module = include_str!("../../../examples/kir/saxpy.kir").parse()?;
    let kernel = &module.kernels[0];
    let launch = Launch {
        block: [8, 1, 1],
        grid: [2, 1, 1],
        ..Launch::default()
    };
    let package = Package::compile(kernel, AmdTarget::mi350x(), launch.block, Route::Reusable)?;
    let params = pack_params(kernel, &[12, 2f32.to_bits().into(), 0, 256])?;
    let input = || Inputs {
        launch,
        params: &params,
        ranges: &[(0, 64), (256, 64)],
        arena: &[0; 320],
    };
    let key = package.workload(&input(), "synthetic")?;
    let sweep = |id: &str| Sweep {
        workload: key.clone(),
        run_id: id.into(),
        input_id: id.into(),
        medians: vec![[1200; 2], [1100; 2], [1000; 2]],
        outputs_ok: true,
        guards_ok: true,
        inputs_ok: true,
    };
    let mut p = Profiles::default();
    assert_eq!(p.record(sweep("one"), sweep("two"))?, 2);
    let path = std::env::temp_dir().join(format!("amd-lookup-{}", std::process::id()));
    std::fs::create_dir(&path)?;
    let file = path.join("synthetic.bin");
    p.save(&file)?;
    let load = || Profiles::load(&file);
    let restored = load()?;
    let read_ns = median_ns(25, load);
    std::fs::remove_file(file)?;
    std::fs::remove_dir(path)?;
    let lookup = || restored.lookup(black_box(&key));
    let empty = Profiles::default();
    let bind = |profiles| package.bind(input(), "synthetic", profiles);
    assert_eq!(lookup(), 2);
    assert_eq!(bind(&restored)?.decision().choice, 2);
    assert_eq!(bind(&empty)?.decision().choice, 0);
    let prepared = package.prepare(&input(), "synthetic", &restored, None)?;
    assert_eq!(prepared.bind(input(), "synthetic")?.decision().choice, 2);
    let warm_ns = median_ns(1000, || prepared.bind(black_box(input()), "synthetic"));
    let lookup_ns = median_ns(5000, lookup);
    let plain_ns = median_ns(1000, || bind(black_box(&empty)));
    let measured_ns = median_ns(1000, || bind(black_box(&restored)));
    println!(
        r#"{{"synthetic":true,"hardware":false,"load_ns":{read_ns},"lookup_ns":{lookup_ns},"bind_ns":{plain_ns},"prepared_bind_ns":{warm_ns},"measured_bind_ns":{measured_ns}}}"#
    );
    Ok(())
}
