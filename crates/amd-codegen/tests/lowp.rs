// SPDX-License-Identifier: MIT OR Apache-2.0
use amd_codegen::{LowPrecision as F, compile_low_precision};
use amd_isa::AmdTarget;

#[test]
fn rejects_partial_tiles_and_unavailable_targets() {
    for f in [F::I8, F::E4M3, F::E2M3, F::E2M1] {
        assert!(compile_low_precision(256, f, AmdTarget::mi300x()).is_err());
        for n in [64, 192, 8192] {
            assert!(compile_low_precision(n, f, AmdTarget::mi350x()).is_err());
        }
        let p = compile_low_precision(128, f, AmdTarget::mi350x()).expect("compile");
        assert!(p.grid(0, 0).is_err());
        assert!(p.pack_inputs(&[], &[]).is_err());
        if f.bits() < 8 {
            assert!(p.pack_inputs(&[255; 16384], &[0; 16384]).is_err());
        }
    }
}
#[test]
fn exact_signed_products_match_dense_host() {
    for (f, one, two) in [
        (F::I8, 1, 2),
        (F::E4M3, 56, 64),
        (F::E2M3, 8, 16),
        (F::E2M1, 2, 4),
    ] {
        let n = 128usize;
        let p = compile_low_precision(n as u32, f, AmdTarget::mi350x()).expect("compile");
        let encode = |v: i32| {
            if f == F::I8 {
                v as u8
            } else {
                let m = match v.abs() {
                    0 => 0,
                    1 => one,
                    _ => two,
                };
                if v < 0 { m | (1 << (f.bits() - 1)) } else { m }
            }
        };
        let mut state = 731u32;
        let mut gen_values = || {
            (0..n * n)
                .map(|_| {
                    state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                    (state >> 16) as i32 % 5 - 2
                })
                .collect::<Vec<_>>()
        };
        let mut a = gen_values();
        let b = gen_values();
        if f == F::I8 {
            a[0] = -128;
            a[n] = 127;
        }
        let codes = |v: &[i32]| v.iter().copied().map(encode).collect::<Vec<_>>();
        let packed = p.pack_inputs(&codes(&a), &codes(&b)).expect("pack");
        assert_eq!(packed.len(), p.byte_lengths().0);
        let (y, _) = p.simulate(&packed).expect("execute");
        for (i, &word) in y.as_chunks::<4>().0.iter().enumerate() {
            let s = (0..n)
                .map(|k| a[i / n * n + k] * b[k * n + i % n])
                .sum::<i32>();
            let expected = if f == F::I8 {
                s.to_le_bytes()
            } else {
                (s as f32).to_le_bytes()
            };
            assert_eq!(word, expected, "{f:?} index {i}");
        }
    }
}

#[test]
fn k128_second_iteration_and_fractional_components() {
    let n = 256usize;
    for (f, one, half) in [(F::E4M3, 56, 48), (F::E2M3, 8, 4), (F::E2M1, 2, 1)] {
        let p = compile_low_precision(256, f, AmdTarget::mi350x()).expect("compile");
        let mut a = vec![0; n * n];
        let b = vec![half; n * n];
        for i in 0..n {
            a[i * n + 16] = one;
            a[i * n + 64] = half;
            a[i * n + 159] = half;
        }
        let x = p.pack_inputs(&a, &b).expect("pack");
        if f == F::E4M3 {
            assert_eq!(x[16], half);
            assert_eq!(x[n * 32], one);
        }
        let (y, _) = p.simulate(&x).expect("product");
        assert!(
            y.as_chunks::<4>()
                .0
                .iter()
                .all(|&v| v == 1f32.to_le_bytes())
        );
    }
}
