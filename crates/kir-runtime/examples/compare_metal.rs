//! See benchmarks/metal/README.md. Metal is a separate, optional executable.
use agx_iogpu::transport::{LiveKernelInput, run_live_kir_batch};
use kir_runtime::{
    Device, FloatMode, KernelBuilder, OptimizationTier, Target, VerifiedKernel, g13, launch_1d,
};
use std::io::Write;
use std::process::{Command, Stdio};
use std::time::Instant;

#[path = "common/accumulate.rs"]
mod accumulate;
#[path = "common/msl.rs"]
mod msl;
use accumulate::{STAGES, TAIL};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

#[derive(Clone, Copy, Debug)]
enum Work {
    Residual,
    Luma,
    Momentum,
    Distance,
    Repeat(usize),
    Forward(usize),
    Separate(usize),
    Chain(usize),
}
use Work::{Chain, Distance, Forward, Luma, Momentum, Repeat, Residual, Separate};

impl Work {
    // All planes are contiguous, 256-byte aligned and multiples of the block size.
    fn spec(self) -> (&'static str, usize, usize, usize, [f32; 3]) {
        match self {
            Repeat(n) => ("repeat", n, 1, 1, [0.; 3]),
            Forward(n) => ("forward", n, 1, 1, [0.; 3]),
            Separate(n) => ("separate", n, 1, 1, [0.; 3]),
            Chain(n) => ("chain", n, 1, 1, [0.; 3]),
            Residual => ("residual", 8 * 4096, 2, 1, [0.; 3]),
            Luma => ("luma", 1920 * 1080, 3, 1, [0.2126, 0.7152, 0.0722]),
            Momentum => ("momentum", 1024 * 1024, 3, 2, [0.9, -0.001, 0.]),
            Distance => ("distance", 1024 * 1024, 3, 1, [-0.25, 0.5, -0.125]),
        }
    }

    fn guarded(self) -> bool {
        matches!(self, Repeat(_) | Forward(_) | Separate(_) | Chain(_))
    }

    fn program(self) -> Result<VerifiedKernel> {
        if self.guarded() {
            let k = accumulate::stage(matches!(self, Repeat(_)), matches!(self, Forward(_)))?;
            return if matches!(self, Chain(_)) {
                Ok(k.then_many(&[&k; STAGES - 1])?)
            } else {
                Ok(k)
            };
        }
        let (name, _, _, _, _) = self.spec();
        let mut k = KernelBuilder::new(name);
        let x = k.input::<f32>("x");
        let y = k.input::<f32>("y");
        let i = k.global_id_x_i32();
        let a = k.load(x, i);
        let b = k.load(y, i);
        let value = if matches!(self, Residual) {
            k.add(a, b)
        } else {
            let z = k.input::<f32>("z");
            let c = k.load(z, i);
            let u = k.scalar::<f32>("u");
            let v = k.scalar::<f32>("v");
            match self {
                Luma => {
                    let w = k.scalar::<f32>("w");
                    let blue = k.mul(w, c);
                    let green = k.fma(v, b, blue);
                    k.fma(u, a, green)
                }
                Momentum => {
                    let velocity = k.inout::<f32>("velocity");
                    let vel = k.fma(u, b, c);
                    k.store(velocity, i, vel);
                    k.fma(v, vel, a)
                }
                Distance => {
                    let w = k.scalar::<f32>("w");
                    let dx = k.add(a, u);
                    let dy = k.add(b, v);
                    let dz = k.add(c, w);
                    let zz = k.mul(dz, dz);
                    let yz = k.fma(dy, dy, zz);
                    k.fma(dx, dx, yz)
                }
                _ => return Err("unexpected workload".into()),
            }
        };
        let out = k.inout::<f32>("out");
        k.store(out, i, value);
        Ok(k.finish()?)
    }

    fn fixture(self) -> (Vec<u8>, Vec<u8>) {
        let (_, n, inputs, outputs, [u, v, w]) = self.spec();
        let bytes = |xs: &[f32]| xs.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>();
        if self.guarded() {
            let mut a = vec![1_f32; 2 * n];
            for (i, x) in a[..n].iter_mut().enumerate() {
                *x = (i % 19) as f32 - 7.;
            }
            let init = bytes(&a);
            let steps = if matches!(self, Repeat(_) | Forward(_)) {
                2
            } else {
                STAGES
            };
            for i in 0..n - TAIL {
                a[n + i] = 1. + steps as f32 * a[i];
            }
            return (init, bytes(&a));
        }
        let mut seed = 0x5eed1234_u32;
        let mut a = vec![f32::from_bits(0x7fc00001); n * (inputs + outputs)];
        for x in &mut a[..n * inputs] {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            let sample = (seed >> 8) as f32 / 16_777_216.;
            *x = if matches!(self, Luma) {
                sample
            } else {
                2. * sample - 1.
            };
        }
        let init = bytes(&a);
        for i in 0..n {
            let (x, y) = (a[i], a[n + i]);
            a[(inputs + outputs - 1) * n + i] = match self {
                Repeat(_) | Forward(_) | Separate(_) | Chain(_) => unreachable!(),
                Residual => x + y,
                Luma => u.mul_add(x, v.mul_add(y, w * a[2 * n + i])),
                Momentum => {
                    let vel = u.mul_add(y, a[2 * n + i]);
                    a[3 * n + i] = vel;
                    v.mul_add(vel, x)
                }
                Distance => {
                    let (dx, dy, dz) = (x + u, y + v, a[2 * n + i] + w);
                    dx.mul_add(dx, dy.mul_add(dy, dz * dz))
                }
            };
        }
        (init, bytes(&a))
    }

    fn parameters(self, program: &VerifiedKernel) -> Result<(Vec<u8>, Vec<usize>)> {
        let (_, n, inputs, outputs, coeffs) = self.spec();
        let mut words = vec![];
        let mut offsets = vec![];
        let mut plane = 0;
        let mut factors = coeffs.iter();
        for (binding, p) in program.bindings().iter().zip(&program.kernel().params) {
            match binding {
                kir_runtime::Binding::Scalar(kir_runtime::Dtype::I32) if self.guarded() => {
                    words.push((n - TAIL) as u64);
                }
                kir_runtime::Binding::Scalar(_) => words.push(u64::from(
                    factors.next().ok_or("missing coefficient")?.to_bits(),
                )),
                _ => {
                    words.push((4 * n * plane) as u64);
                    offsets.push(p.offset as usize);
                    plane += 1;
                }
            }
        }
        assert_eq!(plane, inputs + outputs);
        let params = program.pack_params(&words)?;
        Ok((params, offsets))
    }

    // Compile-only measurements are kept separate from verified execution records.
    fn bench_builds(self, round: usize, tier: OptimizationTier) -> Result<()> {
        let device = Device::new(Target::G13Simulator);
        let mut samples = Vec::with_capacity(21);
        let mut last = None;
        let mut first = 0;
        for i in 0..22 {
            device.clear_cache();
            let start = Instant::now();
            let exe = device.compile_with_tier(&self.program()?, tier, Default::default())?;
            let elapsed = start.elapsed().as_nanos();
            if i == 0 {
                first = elapsed;
            } else {
                samples.push(elapsed);
            }
            last = Some(exe);
        }
        let b = last
            .as_ref()
            .and_then(|e| e.binary())
            .ok_or("missing G13 artifact")?;
        let cycles = agx_codegen::estimate_binary_cycles(&b.tier1.binary)?;
        let mix = agx_codegen::classify_inst_mix(&b.tier1.binary)?;
        println!(
            r#"{{"tier":"{tier:?}","round":{round},"first_ns":{first},"workload":"{}","build_ns":{samples:?},"bytes":{},"gprs":{},"waits":{},"cycles":{},"hash":"{:016x}"}}"#,
            self.spec().0,
            b.silicon.code.len(),
            b.silicon.gpr_count,
            mix.wait,
            cycles.total_cycles,
            agx_codegen::fnv1a64(&b.silicon.code)
        );
        Ok(())
    }

    fn run(
        self,
        tier: OptimizationTier,
        metal: Option<&str>,
        live: bool,
        direct_first: bool,
        msl_first: Option<bool>,
        reps: u32,
    ) -> Result<()> {
        let (name, n, _, _, coeffs) = self.spec();
        let device = Device::new(Target::G13Simulator);
        let mut builds = Vec::new();
        // Include construction, verification, optimization and both encodings.
        let compile = || -> Result<_> {
            device.clear_cache();
            let start = Instant::now();
            let exe = device.compile_with_tier(&self.program()?, tier, Default::default())?;
            Ok((exe, start.elapsed().as_nanos()))
        };
        let (exe, first) = compile()?;
        for _ in 0..21 {
            builds.push(compile()?.1);
        }
        builds.sort_unstable();
        let bundle = exe.binary().ok_or("missing G13 artifact")?;
        let program = exe.program();
        let (init, expected) = self.fixture();
        let launch = launch_1d((n / 256) as u32, 256);
        let (params, offsets) = self.parameters(program)?;
        let mut cpu = init.clone();
        let dispatches = if matches!(self, Separate(_)) {
            STAGES
        } else {
            1
        };
        for _ in 0..dispatches {
            program.run(launch, &params, &mut cpu, &[], FloatMode::G13)?;
        }
        check("KIR CPU", &cpu, &expected)?;
        drop(cpu);
        let tier1 = &bundle.tier1;
        let uniforms = g13::uniforms(
            &params,
            tier1.uniform_regs,
            tier1.ntid_uniform_base,
            launch.block,
        )?;
        let mut sim = init.clone();
        for _ in 0..dispatches {
            sim = g13::simulate(&tier1.binary, launch, 0, &uniforms, &offsets, sim)?;
        }
        check("Tier-1", &sim, &expected)?;
        drop(sim);
        println!(
            r#"{{"tier":"{tier:?}","path":"kir","dispatches":{dispatches},"workload":"{name}","n":{n},"first_ns":{first},"compile_ns":{},"bytes":{},"gprs":{},"hash":"{:016x}","verified":true}}"#,
            builds[10],
            bundle.silicon.code.len(),
            bundle.silicon.gpr_count,
            agx_codegen::fnv1a64(&bundle.silicon.code)
        );
        let input = LiveKernelInput {
            id: name.into(),
            binary: bundle.silicon.clone(),
            grid: launch.grid,
            block: launch.block,
            module_arena: None,
            uniform_template: uniforms,
            rebase_offsets: offsets,
        };
        for direct in [direct_first, !direct_first] {
            if direct {
                if !live {
                    continue;
                }
                let report =
                    run_live_kir_batch(&init, std::slice::from_ref(&input), reps, |_, output| {
                        output == expected
                    })?;
                let [r] = report.results.as_slice() else {
                    return Err("missing live result".into());
                };
                if r.timed_samples != reps
                    || !r.guards_ok
                    || report.pre_recovery_count != report.post_recovery_count
                {
                    return Err("guard or recovery failure".into());
                }
                check("IOGPU", &r.output_global, &expected)?;
                println!(
                    r#"{{"path":"iogpu","tier":"{tier:?}","guards":{},"rc_before":{},"state_nonzero_end":{},"state_fault_line_changed":{},"workload":"{name}","n":{n},"reps":{reps},"gpu_ns":{},"gpu_p90_ns":{},"wall_ns":{},"verified":true,"rc":{}}}"#,
                    r.guards_ok,
                    report.pre_recovery_count,
                    report.state_nonzero_end,
                    report.state_fault_line_changed,
                    r.gpu_p50_ns,
                    r.gpu_p90_ns,
                    r.wall_med_us * 1000,
                    report.post_recovery_count
                );
            } else if let Some(path) = metal {
                let generated = msl_first.map(|_| msl::source(program)).transpose()?;
                let order: &[bool] = match msl_first {
                    Some(true) => &[true, false],
                    Some(false) => &[false, true],
                    None => &[false],
                };
                for &from_kir in order {
                    let mut cmd = Command::new(path);
                    cmd.arg(name).arg(n.to_string()).arg(reps.to_string());
                    if live {
                        cmd.env("FABIMACPTX_MATCH_REPLAYS", "1");
                    }
                    if from_kir {
                        cmd.arg("kir-msl");
                    }
                    let mut child = cmd.stdin(Stdio::piped()).spawn()?;
                    let mut stdin = child.stdin.take().ok_or("missing stdin")?;
                    for c in coeffs {
                        stdin.write_all(&c.to_le_bytes())?;
                    }
                    stdin.write_all(&init)?;
                    stdin.write_all(&expected)?;
                    if from_kir {
                        stdin.write_all(generated.as_ref().ok_or("missing shader")?.as_bytes())?;
                    }
                    drop(stdin);
                    if !child.wait()?.success() {
                        return Err("Metal benchmark failed".into());
                    }
                }
            }
        }
        Ok(())
    }
}

fn check(label: &str, got: &[u8], expected: &[u8]) -> Result<()> {
    if got.len() != expected.len() {
        return Err("incomplete arena".into());
    }
    if let Some(i) = got.iter().zip(expected).position(|(a, b)| a != b) {
        let j = i / 4 * 4;
        return Err(format!(
            "{label} mismatch at float {}: got {:02x?}, expected {:02x?}",
            j / 4,
            &got[j..j + 4],
            &expected[j..j + 4]
        )
        .into());
    }
    Ok(())
}

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let mut metal = None;
    let mut live = false;
    let mut msl_first = None;
    let mut size = None;
    let mut select = None;
    let mut direct_first = false;
    let mut reps = 65;
    let mut builds_only = false;
    let mut requested = None;
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--O1" | "--O2" | "--O3" => {
                let tier = match arg.as_str() {
                    "--O1" => OptimizationTier::O1,
                    "--O3" => OptimizationTier::O3,
                    _ => OptimizationTier::O2,
                };
                if requested.replace(tier).is_some_and(|prior| prior != tier) {
                    return Err("conflicting optimization levels".into());
                }
            }
            "--bench-builds" => builds_only = true,
            "--metal" => metal = Some(args.next().ok_or("expected Metal benchmark path")?),
            "--live" => live = true,
            "--step-size" => size = Some(args.next().ok_or("missing step size")?.parse::<usize>()?),
            "--compare-msl" => {
                msl_first = Some(match args.next().as_deref() {
                    Some("first") => true,
                    Some("last") => false,
                    _ => return Err("expected --compare-msl first|last".into()),
                })
            }
            "--workload" => select = Some(args.next().ok_or("missing workload")?),
            "--direct-first" => direct_first = true,
            "--iters" => reps = args.next().ok_or("expected iterations")?.parse()?,
            _ => return Err(format!("unknown option {arg}").into()),
        }
    }
    if !(1..=128).contains(&reps) {
        return Err("invalid sample count".into());
    }
    if msl_first.is_some() && metal.is_none() {
        return Err("--compare-msl requires --metal".into());
    }
    if size.is_some_and(|n| n == 0 || n > 1 << 24 || n % 256 != 0)
        || (size.is_some() && (select.is_none() || builds_only))
    {
        return Err("select one step with a multiple of 256 up to 2^24".into());
    }
    if live && select.as_deref() == Some("separate") {
        return Err("direct timing requires a single dispatch per replay".into());
    }
    if live && !cfg!(feature = "live-iogpu") {
        return Err("enable the live-iogpu feature for a dedicated test host".into());
    }
    if live && select.is_none() {
        return Err("select one workload for direct benchmarking".into());
    }
    if builds_only {
        if live || metal.is_some() || select.is_some() || direct_first {
            return Err("--bench-builds is an offline four-workload build benchmark".into());
        }
        let mut workloads = [Residual, Luma, Momentum, Distance];
        let mut tiers = [
            OptimizationTier::O1,
            OptimizationTier::O2,
            OptimizationTier::O3,
        ];
        for round in 1..=5 {
            for w in workloads {
                for tier in tiers {
                    if requested.is_none_or(|selected| selected == tier) {
                        w.bench_builds(round, tier)?;
                    }
                }
            }
            tiers.rotate_left(1);
            workloads.rotate_left(1);
        }
        return Ok(());
    }
    let tier = requested.unwrap_or_default();
    let mut found = false;
    let n = size.unwrap_or(1024);
    let works = if size.is_some() {
        [Repeat(n), Forward(n), Separate(n), Chain(n)]
    } else {
        [Residual, Luma, Momentum, Distance]
    };
    for work in works {
        if select.as_ref().is_none_or(|name| name == work.spec().0) {
            work.run(tier, metal.as_deref(), live, direct_first, msl_first, reps)?;
            found = true;
        }
    }
    if !found {
        return Err("unknown workload".into());
    }
    Ok(())
}

/// Freeze the incident's host layout without allocating an arena or opening a
/// device. Addresses here are synthetic. The incident's actual base is unknown.
#[test]
fn hd_luma_offline_submission_layout() -> Result<()> {
    use agx_iogpu::transport::{
        prepare_live_kernel_slot, rebase_uniform_buffer, validate_uniform_offsets,
    };
    let (_, n, inputs, outputs, _) = Luma.spec();
    assert_eq!((n, inputs, outputs), (2_073_600, 3, 1));
    let plane = n * 4;
    let arena = plane * (inputs + outputs);
    assert_eq!(arena, 33_177_600);
    let exe = Device::new(Target::G13Simulator).compile(&Luma.program()?, Default::default())?;
    let bundle = exe.binary().ok_or("missing G13 artifact")?;
    let (params, offsets) = Luma.parameters(exe.program())?;
    let launch = launch_1d((n / 256) as u32, 256);
    assert_eq!(launch.grid, [8100, 1, 1]);
    let uniforms = g13::uniforms(
        &params,
        bundle.tier1.uniform_regs,
        bundle.tier1.ntid_uniform_base,
        launch.block,
    )?;
    validate_uniform_offsets(&uniforms, &offsets, arena)?;
    assert_eq!(offsets.len(), 4);
    let base = agx_iogpu::POOL5_DATA_BASE + 0x4000;
    let rebased = rebase_uniform_buffer(&uniforms, &offsets, base)?;
    for (index, off) in offsets.iter().copied().enumerate() {
        let addr = u64::from_le_bytes(rebased[off..off + 8].try_into()?);
        assert_eq!(addr, base + (index * plane) as u64);
        assert!(addr + plane as u64 <= base + arena as u64);
    }
    let uniform_base = base + (arena as u64 + 16).next_multiple_of(0x4000);
    let (_, cdm) = prepare_live_kernel_slot(
        &bundle.silicon,
        uniform_base,
        0x400,
        0x100,
        launch.grid,
        launch.block,
    )?;
    assert_eq!(u32::from_le_bytes(cdm[8..12].try_into()?), 2_073_600);
    assert_eq!(u32::from_le_bytes(cdm[20..24].try_into()?), 256);
    Ok(())
}

#[test]
fn metal_adapter_preserves_pointwise_parameters_and_guard() -> Result<()> {
    for work in [
        Residual,
        Luma,
        Momentum,
        Distance,
        Repeat(1024),
        Forward(1024),
        Separate(1024),
        Chain(1024),
    ] {
        let kernel = work.program()?.optimized(false)?;
        let shader = msl::source(&kernel)?;
        let (_, _, inputs, outputs, _) = work.spec();
        assert_eq!(shader.matches(" = a + ").count(), inputs + outputs);
        assert!(shader.contains("kernel void work("));
        assert!(!shader.contains("get_group_id") && !shader.contains("get_local_id"));
        assert_eq!(shader.contains("n - 11u"), work.guarded());
        assert_eq!(shader.contains(") return;"), work.guarded());
        assert_eq!(
            shader.contains("fma("),
            matches!(work, Luma | Momentum | Distance)
        );
    }
    Ok(())
}

#[test]
fn separate_and_fused_have_identical_inputs_and_guarded_outputs() {
    let (init, expected) = Separate(1024).fixture();
    assert_eq!((init.clone(), expected.clone()), Chain(1024).fixture());
    assert_eq!(&init[..4096], &expected[..4096]);
    assert_ne!(&init[4096..], &expected[4096..]);
    let tail = init.len() - TAIL * 4;
    assert_eq!(&init[tail..], &expected[tail..]);
    assert_eq!(Repeat(1024).fixture(), Forward(1024).fixture());
}
