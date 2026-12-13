use agx_codegen::{FpPolicy, OptLevel, classify_inst_mix};
use kir_runtime::{
    Argument, Device, KernelBuilder, OptimizationTier, Target, VerifiedKernel, g13, launch_1d,
};

fn accumulate(recompute_index: bool) -> VerifiedKernel {
    let mut k = KernelBuilder::new("accumulate");
    let a = k.input::<f32>("a");
    let b = k.inout::<f32>("b");
    let i = k.global_id_x_i32();
    let x = k.load(a, i);
    let y = k.load(b, i);
    let sum = k.add(x, y);
    k.store(b, i, sum);
    let j = if recompute_index {
        k.global_id_x_i32()
    } else {
        i
    };
    let saved = k.load(b, j);
    let twice = k.load(a, i);
    let out = k.add(saved, twice);
    k.store(b, i, out);
    k.finish().expect("pointwise kernel")
}

#[test]
fn memory_facts_require_proven_addresses_and_binding_independence() {
    let device = Device::new(Target::G13Simulator);
    for different_index in [false, true] {
        let k = accumulate(different_index);
        for tier in [OptimizationTier::O2, OptimizationTier::O3] {
            let exe = device
                .compile_with_tier(&k, tier, Default::default())
                .expect("compile");
            let tier1 = &exe.binary().expect("binary").tier1;
            let mix = classify_inst_mix(&tier1.binary).expect("decode");
            let stats = tier1.opt_report;
            if tier == OptimizationTier::O2 {
                assert_eq!((mix.dev_ld, mix.dev_st), (4, 2));
            } else {
                assert_eq!(stats.loads_reused, 1);
                let eliminated = usize::from(!different_index);
                assert_eq!(
                    (stats.stores_forwarded, stats.stores_removed),
                    (eliminated, eliminated)
                );
                assert_eq!((mix.dev_ld, mix.dev_st), (3 - eliminated, 2 - eliminated));
            }
            let a = device.buffer_from(&[1_f32, 2., -3., 4.]);
            let mut b = device.buffer_from(&[10_f32; 4]);
            exe.launch(launch_1d(1, 4), &mut [a.input(), b.inout()])
                .expect("checked launch");
            assert_eq!(a.read(), [1., 2., -3., 4.]);
            assert_eq!(b.read(), [12., 14., 4., 18.]);
        }
    }
}

#[test]
fn raw_arguments_may_alias_even_when_parameter_slots_differ() {
    let k = accumulate(false);
    let code = g13::compile(
        k.kernel(),
        OptLevel::O3 {
            schedule: None,
            fp_policy: FpPolicy::Strict,
            scoreboard: Default::default(),
        },
    )
    .expect("raw compile");
    let t = &code.tier1;
    assert_eq!(t.opt_report.stores_forwarded, 1);
    assert_eq!(t.opt_report.loads_reused, 0);
    assert_eq!(t.opt_report.stores_removed, 0);
    let params = k.pack_params(&[0, 0]).expect("same buffer");
    let launch = launch_1d(1, 4);
    let uniforms = g13::uniforms(&params, t.uniform_regs, t.ntid_uniform_base, launch.block)
        .expect("uniforms");
    let initial = 2_f32.to_le_bytes().repeat(4);
    let result =
        g13::simulate(&t.binary, launch, 0, &uniforms, &[0, 8], initial).expect("simulate alias");
    // The second load of a must see b's store because a and b are identical.
    assert_eq!(result, 8_f32.to_le_bytes().repeat(4));
}

fn update(multiply: bool) -> VerifiedKernel {
    let mut k = KernelBuilder::new("update");
    let n = k.scalar::<i32>("n");
    let x = k.input::<f32>("x");
    let y = k.inout::<f32>("y");
    let z = k.inout::<f32>("z");
    let i = k.global_id_x_i32();
    k.return_if_ge(i, n);
    let a = k.load(x, i);
    let b = k.load(y, i);
    let c = k.load(z, i);
    let d = if multiply { k.mul(a, b) } else { k.add(a, b) };
    k.store(y, i, d);
    let e = k.add(c, d);
    k.store(z, i, e);
    k.finish().expect("update")
}

#[test]
fn one_pass_chain_matches_separate_launches_with_two_outputs_and_tails() {
    let add = update(false);
    let mul = update(true);
    let chain = add.then_many(&[&mul, &add]).expect("chain");
    assert_eq!(add.then_many(&[]).expect("empty chain"), add);
    assert!(add.then_many(&[&mul, &accumulate(false)]).is_err());
    let device = Device::new(Target::G13Simulator);
    for active in [0, 1, 7, 8] {
        let run = |kernels: &[&VerifiedKernel], tier| {
            let x = device.buffer_from(&[2_f32; 8]);
            let mut y = device.buffer_from(&[1_f32; 8]);
            let mut z = device.buffer_from(&[3_f32; 8]);
            for k in kernels {
                let exe = device
                    .compile_with_tier(k, tier, Default::default())
                    .expect("compile");
                exe.launch(
                    launch_1d(2, 4),
                    &mut [Argument::scalar(active), x.input(), y.inout(), z.inout()],
                )
                .expect("launch");
            }
            (x.read(), y.read(), z.read())
        };
        let expected = run(&[&add, &mul, &add], OptimizationTier::O2);
        let got = run(&[&chain], OptimizationTier::O3);
        assert_eq!(got, expected);
        for i in 0..8 {
            assert_eq!(
                (got.1[i], got.2[i]),
                if i < active as usize {
                    (8., 20.)
                } else {
                    (1., 3.)
                }
            );
        }
    }
}
