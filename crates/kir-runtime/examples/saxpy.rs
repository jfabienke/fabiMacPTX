//! No text parser, JSON files or CLI subprocesses.
use kir_runtime::{Argument, Device, FloatMode, KernelBuilder, Target, VerifiedKernel, launch_1d};

fn saxpy() -> Result<VerifiedKernel, kir::Error> {
    let mut k = KernelBuilder::new("saxpy");
    let n = k.scalar::<i32>("n");
    let alpha = k.scalar::<f32>("alpha");
    let x = k.input::<f32>("x");
    let y = k.inout::<f32>("y");
    let i = k.global_id_x_i32();
    k.return_if_ge(i, n);
    let xi = k.load(x, i);
    let yi = k.load(y, i);
    let result = k.fma(alpha, xi, yi);
    k.store(y, i, result);
    k.finish()
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let program = saxpy()?;
    let host_x: Vec<_> = (0..16).map(|i| i as f32).collect();
    let mut targets = vec![Target::Cpu(FloatMode::G13), Target::G13Simulator];
    if std::env::args().any(|a| a == "--live") {
        #[cfg(feature = "live-iogpu")]
        targets.push(Target::G13Live);
        #[cfg(not(feature = "live-iogpu"))]
        return Err("live-iogpu feature required".into());
    }
    for target in targets.drain(..) {
        let device = Device::new(target);
        let executable = device.compile(&program, Default::default())?;
        let x = device.buffer_from(&host_x);
        let mut y = device.buffer_from(&[1.0_f32; 16]);
        let report = executable.launch(
            launch_1d(2, 8),
            &mut [
                Argument::scalar(12_i32),
                Argument::scalar(2.0_f32),
                x.input(),
                y.inout(),
            ],
        )?;
        assert_eq!(x.read(), host_x);
        assert_eq!(
            y.read(),
            [
                1., 3., 5., 7., 9., 11., 13., 15., 17., 19., 21., 23., 1., 1., 1., 1.
            ]
        );
        println!("{report:?} {:?}", y.read());
    }
    Ok(())
}
