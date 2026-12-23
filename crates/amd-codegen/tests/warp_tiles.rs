// SPDX-License-Identifier: MIT OR Apache-2.0
use amd_codegen::general::compile_for_launch;
use amd_isa::{AmdInst, AmdTarget, Mfma};
use kir::interp::{Launch, pack_params, run};
use kir::ir::Module;
type Test = Result<(), Box<dyn std::error::Error>>;

const GEMM: &str = r#"kir 1
kernel gemm 0 0 32
param a i64 0 8
param b i64 8 8
param c i64 16 8
param d i64 24 8
block ^0
  %0:i64 = const 0x0
  %1:ptr.param = address %0
  %2:i64 = load gpu relaxed %1
  %3:i64 = const 0x8
  %4:ptr.param = address %3
  %5:i64 = load gpu relaxed %4
  %6:i64 = const 0x10
  %7:ptr.param = address %6
  %8:i64 = load gpu relaxed %7
  %9:i64 = const 0x18
  %10:ptr.param = address %9
  %11:i64 = load gpu relaxed %10
  %12:ptr.global = address %2
  %13:ptr.global = address %5
  %14:ptr.global = address %8
  %15:ptr.global = address %11
  %16:i32 = const 0x4
  %17:i32 = const 0x8
  %18:f64 = const 0x0
  %19:f64 = const 0x4000000000000000
  %20:f64 = const 0xbff0000000000000
  %21:frag1.f64 = matrix load.a f64 %12 %16
  %22:frag1.f64 = matrix load.b f64 %13 %16
  %23:frag2.f64 = pack %18 %18
  %24:frag2.f64 = matrix mma f64 %21 %22 %23
  %25:frag2.f64 = matrix load.c f64 %14 %17
  %26:f64 = extract 0 %24
  %27:f64 = extract 1 %24
  %28:f64 = extract 0 %25
  %29:f64 = extract 1 %25
  %30:f64 = alu mul false false rne false false %28 %20
  %31:f64 = alu mul false false rne false false %29 %20
  %32:f64 = alu fma false false rne false false %26 %19 %30
  %33:f64 = alu fma false false rne false false %27 %19 %31
  %34:frag2.f64 = pack %32 %33
  = matrix store.d f64 %15 %34 %17
  ret
end
"#;
#[test]
fn scaled_product_uses_mfma_and_fused_epilogue() -> Test {
    let m: Module = GEMM.parse()?;
    let k = &m.kernels[0];
    let params = pack_params(k, &[0, 256, 512, 1024])?;
    let buffers = [(0, 256), (256, 256), (512, 512), (1024, 512)];
    let launch = Launch {
        block: [32, 1, 1],
        ..Launch::default()
    };
    for target in [AmdTarget::mi300x(), AmdTarget::mi350x()] {
        let p = compile_for_launch(k, target, launch, &params, &buffers)?;
        let art = p.artifact();
        let info = art.hsaco_info();
        let code = amd_isa::decode_program(
            target.arch(),
            &art.hsaco_bytes()[info.code_file_offset..][..info.code_bytes],
        )?;
        assert!(code.iter().any(|i| matches!(
            i,
            AmdInst::Matrix {
                kind: Mfma::F64,
                ..
            }
        )));
        for scale in [1., -0.25] {
            let mut input = (0..192)
                .flat_map(|x| (scale * f64::from(x)).to_le_bytes())
                .collect::<Vec<_>>();
            let mut cpu = input.clone();
            run(k, launch, &params, &mut cpu, &[])?;
            p.simulate(launch.grid, &params, &mut input, &buffers)?;
            assert_eq!(input, cpu);
            for row in 0..8 {
                for col in 0..8 {
                    let sum = (0..4)
                        .map(|k| ((row * 4 + k) * (32 + col * 4 + k)) as f64)
                        .sum::<f64>();
                    let index = row * 8 + col;
                    let want = 2. * scale * scale * sum - scale * (64 + index) as f64;
                    let start = 1024 + 8 * index;
                    assert_eq!(&input[start..start + 8], &want.to_le_bytes());
                }
            }
        }
    }
    Ok(())
}

#[test]
fn reject_permuted_fragments_aliases_overlapping_warps_and_truncation() -> Test {
    let valid: Module = GEMM.parse()?;
    let k = &valid.kernels[0];
    let buffers = [(0, 256), (256, 256), (512, 512), (1024, 512)];
    let launch = Launch {
        block: [32, 1, 1],
        ..Launch::default()
    };
    let params = pack_params(k, &[0, 256, 512, 1024])?;
    let t = AmdTarget::mi350x();
    for src in [
        GEMM.replace("pack %32 %33", "pack %33 %32"),
        GEMM.replace("const 0x4\n", "const 0x8\n"),
        GEMM.replace("mma f64 %21 %22", "mma f64 %22 %21"),
    ] {
        let m: Module = src.parse()?;
        assert!(compile_for_launch(&m.kernels[0], t, launch, &params, &buffers).is_err());
    }
    for width in [16, 64] {
        assert!(
            compile_for_launch(
                k,
                t,
                Launch {
                    block: [width, 1, 1],
                    ..launch
                },
                &params,
                &buffers
            )
            .is_err()
        );
    }
    let alias = pack_params(k, &[0, 256, 512, 512])?;
    assert!(compile_for_launch(k, t, launch, &alias, &buffers).is_err());
    let mut short = buffers;
    short[3].1 -= 8;
    assert!(compile_for_launch(k, t, launch, &params, &short).is_err());
    Ok(())
}

#[test]
fn reusable_warp_product_accepts_new_strides_and_offsets() -> Test {
    let source = GEMM
        .replace("0 0 32", "0 0 36")
        .replace("block ^0", "param pitch i32 32 4\nblock ^0")
        .replace(
            "%16:i32 = const 0x4",
            "%35:i64 = const 0x20\n  %36:ptr.param = address %35\n  %16:i32 = load gpu relaxed %36",
        );
    let m: Module = source.parse()?;
    let k = &m.kernels[0];
    let launch = Launch {
        block: [32, 1, 1],
        ..Launch::default()
    };
    for target in [AmdTarget::mi300x(), AmdTarget::mi350x()] {
        let p = amd_codegen::general::compile_reusable(k, target, launch.block)?;
        for pitch in [4usize, 6, 9] {
            let size = 8 * pitch * 8;
            let c = 2 * size;
            let d = c + 512;
            let layout = [(0, size), (size, size), (c, 512), (d, 512)];
            let params = pack_params(k, &[0, size as u64, c as u64, d as u64, pitch as u64])?;
            let mut out = (0..d / 8 + 64)
                .flat_map(|x| ((x as f64) - 100.).to_le_bytes())
                .collect::<Vec<_>>();
            let mut expected = out.clone();
            run(k, launch, &params, &mut expected, &[])?;
            p.simulate(launch, &params, &mut out, &[], &layout)?;
            assert_eq!(out, expected);
        }
    }
    Ok(())
}
