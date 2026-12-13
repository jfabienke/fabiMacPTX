//! Offline matched compilation and equivalence checks for memory and fusion passes.
use agx_codegen::{classify_inst_mix, estimate_binary_cycles};
use kir_runtime::{
    Argument, Device, Executable, OptimizationTier, Target, VerifiedKernel, launch_1d,
};
use std::time::Instant;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

#[derive(Clone, Copy, Debug)]
enum Work {
    Repeat,
    Forward,
    Separate,
    Pairwise,
    Chain,
}

#[path = "common/accumulate.rs"]
mod accumulate;
use accumulate::{STAGES, TAIL};
const ACTIVE: usize = 1024 - TAIL;

fn build(device: &Device, work: Work, tier: OptimizationTier) -> Result<Executable> {
    let compile = |k: &VerifiedKernel| device.compile_with_tier(k, tier, Default::default());
    let first = accumulate::stage(matches!(work, Work::Repeat), matches!(work, Work::Forward))?;
    match work {
        Work::Chain => Ok(compile(&first.then_many(&[&first; STAGES - 1])?)?),
        Work::Pairwise => {
            let mut program = first.clone();
            for _ in 1..STAGES {
                program = program.then(&first)?;
            }
            Ok(compile(&program)?)
        }
        _ => Ok(compile(&first)?),
    }
}

fn measure(work: Work, tier: OptimizationTier, round: usize) -> Result<()> {
    let d = Device::new(Target::G13Simulator);
    let launches = if matches!(work, Work::Separate) {
        STAGES
    } else {
        1
    };
    let mut times = Vec::with_capacity(21);
    let _warmup = build(&d, work, tier)?;
    for _ in 0..21 {
        d.clear_cache();
        let start = Instant::now();
        let _built = build(&d, work, tier)?;
        times.push(start.elapsed().as_nanos());
    }
    let exe = build(&d, work, tier)?;
    let b = exe.binary().ok_or("missing binary")?;
    let mix = classify_inst_mix(&b.tier1.binary)?;
    let cycles = estimate_binary_cycles(&b.tier1.binary)?.total_cycles;
    let input: Vec<f32> = (0..1024).map(|i| (i % 19) as f32 - 7.).collect();
    let x = d.buffer_from(&input);
    let mut y = d.buffer_from(&[1_f32; 1024]);
    let start = Instant::now();
    for _ in 0..launches {
        exe.launch(
            launch_1d(4, 256),
            &mut [Argument::scalar(ACTIVE as i32), x.input(), y.inout()],
        )?;
    }
    let checked_ns = start.elapsed().as_nanos();
    let count = if matches!(work, Work::Repeat | Work::Forward) {
        2
    } else {
        STAGES
    };
    let mut expected = vec![1_f32; 1024];
    for _ in 0..count {
        for i in 0..ACTIVE {
            expected[i] += input[i];
        }
    }
    assert_eq!(y.read(), expected);
    assert_eq!(x.read(), input);
    println!(
        r#"{{"round":{round},"work":"{work:?}","tier":"{tier:?}","build_ns":{times:?},"launches":{launches},"checked_ns":{checked_ns},"bytes":{},"gprs":{},"loads":{},"stores":{},"waits":{},"cycles":{},"verified":true}}"#,
        b.silicon.code.len(),
        b.silicon.gpr_count,
        mix.dev_ld * launches,
        mix.dev_st * launches,
        mix.wait * launches,
        cycles * launches as u64
    );
    Ok(())
}

fn main() -> Result<()> {
    let mut works = [
        Work::Repeat,
        Work::Forward,
        Work::Separate,
        Work::Pairwise,
        Work::Chain,
    ];
    let mut tiers = [OptimizationTier::O2, OptimizationTier::O3];
    for round in 1..=5 {
        for work in works {
            for tier in tiers {
                measure(work, tier, round)?;
            }
        }
        works.rotate_left(1);
        tiers.rotate_left(1);
    }
    Ok(())
}
