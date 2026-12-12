//! See benchmarks/metal/README.md. Metal is a separate, optional executable.
use agx_iogpu::transport::{LiveKernelInput, run_live_kir_batch};
use kir_runtime::{Device, FloatMode, KernelBuilder, Target, VerifiedKernel, g13, launch_1d};
use std::io::Write;
use std::process::{Command, Stdio};
use std::time::Instant;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

#[derive(Clone, Copy, Debug)]
enum Work {
    Residual,
    Luma,
    Momentum,
    Distance,
}
use Work::{Distance, Luma, Momentum, Residual};

impl Work {
    // All planes are contiguous, 256-byte aligned and multiples of the block size.
    fn spec(self) -> (&'static str, usize, usize, usize, [f32; 3]) {
        match self {
            Residual => ("residual", 8 * 4096, 2, 1, [0.; 3]),
            Luma => ("luma", 1920 * 1080, 3, 1, [0.2126, 0.7152, 0.0722]),
            Momentum => ("momentum", 1024 * 1024, 3, 2, [0.9, -0.001, 0.]),
            Distance => ("distance", 1024 * 1024, 3, 1, [-0.25, 0.5, -0.125]),
        }
    }

    fn program(self) -> Result<VerifiedKernel> {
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
                Residual => return Err("unexpected workload".into()),
            }
        };
        let out = k.inout::<f32>("out");
        k.store(out, i, value);
        Ok(k.finish()?)
    }

    fn fixture(self) -> (Vec<u8>, Vec<u8>) {
        let (_, n, inputs, outputs, [u, v, w]) = self.spec();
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
        let bytes = |xs: &[f32]| xs.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>();
        let init = bytes(&a);
        for i in 0..n {
            let (x, y) = (a[i], a[n + i]);
            a[(inputs + outputs - 1) * n + i] = match self {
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

    fn run(self, metal: Option<&str>, live: bool, direct_first: bool, reps: u32) -> Result<()> {
        let (name, n, _, _, coeffs) = self.spec();
        let device = Device::new(Target::G13Simulator);
        let mut builds = Vec::new();
        // Include construction, verification, optimization and both encodings.
        let compile = || -> Result<_> {
            device.clear_cache();
            let start = Instant::now();
            let exe = device.compile(&self.program()?, Default::default())?;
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
        program.run(launch, &params, &mut cpu, &[], FloatMode::G13)?;
        check("KIR CPU", &cpu, &expected)?;
        drop(cpu);
        let tier = &bundle.tier1;
        let uniforms = g13::uniforms(
            &params,
            tier.uniform_regs,
            tier.ntid_uniform_base,
            launch.block,
        )?;
        let sim = g13::simulate(&tier.binary, launch, 0, &uniforms, &offsets, init.clone())?;
        check("Tier-1", &sim, &expected)?;
        drop(sim);
        println!(
            r#"{{"path":"kir","workload":"{name}","n":{n},"first_ns":{first},"compile_ns":{},"bytes":{},"gprs":{},"verified":true}}"#,
            builds[10],
            bundle.silicon.code.len(),
            bundle.silicon.gpr_count
        );
        let input = LiveKernelInput {
            id: name.into(),
            binary: bundle.silicon.clone(),
            grid: launch.grid,
            block: launch.block,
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
                    r#"{{"path":"iogpu","workload":"{name}","n":{n},"reps":{reps},"gpu_ns":{},"gpu_p90_ns":{},"wall_ns":{},"verified":true,"rc":{}}}"#,
                    r.gpu_p50_ns,
                    r.gpu_p90_ns,
                    r.wall_med_us * 1000,
                    report.post_recovery_count
                );
            } else if let Some(path) = metal {
                let mut child = Command::new(path)
                    .arg(name)
                    .arg(n.to_string())
                    .arg(reps.to_string())
                    .stdin(Stdio::piped())
                    .spawn()?;
                let mut stdin = child.stdin.take().ok_or("missing stdin")?;
                for c in coeffs {
                    stdin.write_all(&c.to_le_bytes())?;
                }
                stdin.write_all(&init)?;
                stdin.write_all(&expected)?;
                drop(stdin);
                if !child.wait()?.success() {
                    return Err("Metal benchmark failed".into());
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
    let mut select = None;
    let mut direct_first = false;
    let mut reps = 65;
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--metal" => metal = Some(args.next().ok_or("expected Metal benchmark path")?),
            "--live" => live = true,
            "--workload" => select = Some(args.next().ok_or("missing workload")?),
            "--direct-first" => direct_first = true,
            "--iters" => reps = args.next().ok_or("expected iterations")?.parse()?,
            _ => return Err(format!("unknown option {arg}").into()),
        }
    }
    if !(1..=128).contains(&reps) {
        return Err("invalid sample count".into());
    }
    if live && !cfg!(feature = "live-iogpu") {
        return Err("enable the live-iogpu feature for a dedicated test host".into());
    }
    if live && select.is_none() {
        return Err("select one workload for direct benchmarking".into());
    }
    let mut found = false;
    for work in [Residual, Luma, Momentum, Distance] {
        if select.as_ref().is_none_or(|name| name == work.spec().0) {
            work.run(metal.as_deref(), live, direct_first, reps)?;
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
