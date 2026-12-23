// SPDX-License-Identifier: MIT OR Apache-2.0
use amd_codegen::general::{compile, compile_for_launch};
use amd_isa::AmdTarget;
use kir::interp::{Launch, pack_params, run};
use kir::ir::Module;
type Test = Result<(), Box<dyn std::error::Error>>;

fn check(source: &str, block: u32) -> Test {
    let m: Module = source.parse()?;
    let k = &m.kernels[0];
    let len = block as usize * 4;
    let params = pack_params(k, &[0, len as u64])?;
    let mut arena = (0..block).flat_map(u32::to_le_bytes).collect::<Vec<_>>();
    arena.resize(2 * len, 0x55);
    let mut cpu = arena.clone();
    run(
        k,
        Launch {
            block: [block, 1, 1],
            ..Launch::default()
        },
        &params,
        &mut cpu,
        &[],
    )?;
    assert_ne!(arena, cpu);
    for target in [AmdTarget::mi300x(), AmdTarget::mi350x()] {
        let p = compile(k, target, [block, 1, 1], true)?;
        assert_eq!(p.artifact().contract().max_grid_x, 1);
        let mut got = arena.clone();
        let buffers = [(0, len), (len, len)];
        assert!(p.simulate([2, 1, 1], &params, &mut got, &buffers).is_err());
        assert!(
            p.simulate([1, 1, 1], &params, &mut got, &[(0, len - 4), (len, len)])
                .is_err()
        );
        assert!(p.simulate([1, 1, 1], &[0; 16], &mut got, &buffers).is_err());
        assert_eq!(got, arena);
        p.simulate([1, 1, 1], &params, &mut got, &buffers)?;
        assert_eq!(got, cpu);
    }
    Ok(())
}

#[test]
fn shared_exchange_across_and_within_waves() -> Test {
    let s = include_str!("../../../examples/kir/shared_reverse.kir");
    check(s, 8)?;
    for n in [64, 128, 192, 512] {
        let source = s
            .replace("reverse 32", &format!("reverse {}", 4 * n))
            .replace("const 0x7", &format!("const 0x{:x}", n - 1));
        check(&source, n)?;
    }
    let missing: Module = s.replace("  = barrier sync false true %14\n", "").parse()?;
    assert!(compile(&missing.kernels[0], AmdTarget::mi350x(), [8, 1, 1], true).is_err());
    Ok(())
}

const PROGRAM: &str = r#"kir 1
kernel transform 0 0 16
param x i64 0 8
param y i64 8 8
block ^0
  %0:i64 = const 0x0
  %1:ptr.param = address %0
  %2:i64 = load gpu relaxed %1
  %3:i64 = const 0x8
  %4:ptr.param = address %3
  %5:i64 = load gpu relaxed %4
  %6:i32 = special tid.x
  %7:i64 = cvt false false false rne false false %6
  %8:i64 = const 0x4
  %9:i64 = alu mul false false rne false false %7 %8
  %10:i64 = alu add false false rne false false %2 %9
  %11:ptr.global = address %10
  %12:i32 = load gpu relaxed %11
  %13:i32 = const 0xffffffff
  %14:i32 = redux add false %12 %13
  %15:i64 = alu add false false rne false false %5 %9
  %16:ptr.global = address %15
  = store gpu relaxed %16 %14
  ret
end
"#;

#[test]
fn reductions_preserve_logical_warp_boundaries() -> Test {
    for op in ["add", "min", "max", "or", "and", "xor"] {
        for n in [32, 64, 96, 128] {
            check(&PROGRAM.replace("redux add", &format!("redux {op}")), n)?;
        }
    }
    for mask in ["0x7fffffff", "0xffff"] {
        let m: Module = PROGRAM.replace("0xffffffff", mask).parse()?;
        assert!(compile(&m.kernels[0], AmdTarget::mi350x(), [64, 1, 1], true).is_err());
    }
    Ok(())
}

#[test]
fn block_arguments_diamonds_and_constant_trips() -> Test {
    let s = PROGRAM.replace(
        "  %14:i32 = redux add false %12 %13",
        r#"  %17:i32 = const 0x10
  %18:pred = cmp lt false false %6 %17
  cond %18 ^1 | ^2
block ^1
  %19:i32 = alu sub false false rne false false %13 %12
  br ^3 %19
block ^2
  %20:i32 = alu mul false false rne false false %12 %12
  br ^3 %20
block ^3 %21:i32
  %22:i32 = const 0x0
  %23:i32 = const 0x1
  br ^4 %22 %21
block ^4 %24:i32 %25:i32
  %26:i32 = alu add false false rne false false %25 %24
  %27:i32 = alu add false false rne false false %24 %23
  %28:pred = cmp lt false false %27 %17
  cond %28 ^4 %27 %26 | ^5 %26
block ^5 %14:i32"#,
    );
    check(&s, 45)?;
    let m: Module = s.replace("%24 %23", "%24 %22").parse()?;
    assert!(compile(&m.kernels[0], AmdTarget::mi300x(), [45, 1, 1], true).is_err());
    let effect = s
        .replace("  br ^3 %19", "  = store gpu relaxed %11 %19\n  br ^3 %19")
        .replace(
            "  br ^3 %20",
            "  %29:i32 = load gpu relaxed %11\n  br ^3 %29",
        );
    check(&effect, 45)?;
    let bad: Module = effect
        .replace("store gpu relaxed", "store gpu volatile")
        .parse()?;
    assert!(compile(&bad.kernels[0], AmdTarget::mi300x(), [45, 1, 1], true).is_err());
    Ok(())
}

#[test]
fn segmented_shuffle_returns_validity_and_stays_in_its_warp() -> Test {
    for (mode, ctrl) in [
        ("up", 0),
        ("down", 31),
        ("idx", 0x1807),
        ("bfly", 0x101f),
        ("down_zero", 0x1807),
    ] {
        let src = PROGRAM.replace(
            "  %14:i32 = redux add false %12 %13",
            &format!(
                r#"  %17:i32 = const 0x{ctrl:x}
  %18:i32 = const 0x3
  %19:i32 %20:pred = shuffle {mode} %12 %18 %17 %13
  %14:i32 = select %20 %19 %13"#
            ),
        );
        check(&src, 128)?;
    }
    Ok(())
}

#[test]
fn specialized_loop_keeps_fp64_payloads_dynamic_and_checks_launch() -> Test {
    let source=PROGRAM.replace("0 0 16","0 0 20")
        .replace("block ^0","param limit i32 16 4\nblock ^0")
        .replace("const 0x4","const 0x8")
        .replace("  %12:i32 = load gpu relaxed %11\n  %13:i32 = const 0xffffffff\n  %14:i32 = redux add false %12 %13",r#"  %17:i64 = const 0x10
  %18:ptr.param = address %17
  %19:i32 = load gpu relaxed %18
  %20:pred = cmp lt false false %6 %19
  cond %20 ^1 | ^4
block ^1
  %12:f64 = load gpu relaxed %11
  %21:i32 = const 0x0
  %22:i32 = const 0x1
  br ^2 %21 %12
block ^2 %23:i32 %24:f64
  %25:f64 = alu fma false false rne false false %24 %12 %12
  %26:i32 = alu add false false rne false false %23 %22
  %27:pred = cmp lt false false %26 %19
  cond %27 ^2 %26 %25 | ^3 %25
block ^3 %14:f64"#)
        .replace("  ret","  br ^4\nblock ^4\n  ret");
    let module: Module = source.parse()?;
    let k = &module.kernels[0];
    let launch = Launch {
        block: [45, 1, 1],
        ..Launch::default()
    };
    let params = pack_params(k, &[0, 24, 3])?;
    let buffers = [(0, 24), (24, 24)];
    for target in [AmdTarget::mi300x(), AmdTarget::mi350x()] {
        let p = compile_for_launch(k, target, launch, &params, &buffers)?;
        assert_eq!(p.max_grid_x(), 1);
        for values in [[1., 2., 3.], [-1., 0.125, -2.5]] {
            let mut arena = values
                .into_iter()
                .flat_map(f64::to_le_bytes)
                .collect::<Vec<_>>();
            arena.resize(48, 0xa5);
            let mut cpu = arena.clone();
            run(k, launch, &params, &mut cpu, &[])?;
            let changed = pack_params(k, &[0, 24, 2])?;
            assert!(p.simulate([1; 3], &changed, &mut arena, &buffers).is_err());
            assert!(
                p.simulate([2, 1, 1], &params, &mut arena, &buffers)
                    .is_err()
            );
            assert!(
                p.simulate([1; 3], &params, &mut arena, &[(0, 16), (24, 24)])
                    .is_err()
            );
            p.simulate([1; 3], &params, &mut arena, &buffers)?;
            assert_eq!(arena, cpu);
        }
        let too_many = pack_params(k, &[0, 24, 4])?;
        assert!(compile_for_launch(k, target, launch, &too_many, &buffers).is_err());
        let a = p.artifact();
        let info = a.hsaco_info();
        let mut code = amd_isa::decode_program(
            target.arch(),
            &a.hsaco_bytes()[info.code_file_offset..][..info.code_bytes],
        )?;
        let i = code
            .iter()
            .position(|i| matches!(i, amd_isa::AmdInst::ExecMove { restore: true, .. }))
            .ok_or("missing restore")?;
        code.remove(i);
        assert!(amd_codegen::verify_hazards(target, &a.contract().abi, &code).is_err());
        assert!(matches!(
            amd_codegen::execute_decoded(
                target,
                &info.descriptor,
                &code,
                1,
                64,
                0,
                &mut amd_codegen::SimMemory::new()
            ),
            Err(amd_codegen::SimError::InvalidLaunch(_))
        ));
    }
    Ok(())
}

#[test]
fn specialized_exchange_checks_shared_order_and_allocation() -> Test {
    let src = include_str!("../../../examples/kir/shared_reverse.kir");
    for width in [8, 1024] {
        let n = width as usize * 4;
        let s = src
            .replace("reverse 32", &format!("reverse {n}"))
            .replace("const 0x7", &format!("const 0x{:x}", width - 1));
        let launch = Launch {
            block: [width, 1, 1],
            ..Launch::default()
        };
        let buffers = [(0, n), (n, n)];
        let m: Module = s.parse()?;
        let k = &m.kernels[0];
        let params = pack_params(k, &[0, n as u64])?;
        let target = AmdTarget::mi350x();
        let p = compile_for_launch(k, target, launch, &params, &buffers)?;
        let mut arena = (0..width).flat_map(u32::to_le_bytes).collect::<Vec<_>>();
        arena.resize(2 * n, 0);
        p.simulate([1; 3], &params, &mut arena, &buffers)?;
        assert_eq!(
            arena[n..],
            (0..width)
                .rev()
                .flat_map(u32::to_le_bytes)
                .collect::<Vec<_>>()
        );
        let bad: Module = s.replace("  = barrier sync false true %14\n", "").parse()?;
        assert!(compile_for_launch(&bad.kernels[0], target, launch, &params, &buffers).is_err());
    }
    Ok(())
}

#[test]
fn fp64_global_ssa_reuses_one_object_across_grids() -> Test {
    let source = include_str!("../../../examples/kir/vec_add.kir")
        .replace("f32", "f64")
        .replace("const 0x4", "const 0x8")
        .replace(
            "  %22:f64 = alu add false false rne false false %18 %21",
            r#"  %25:f64 = const 0x4000000000000000
  %26:f64 = alu mul false false rne false false %18 %25
  %27:f64 = alu add false false rne false false %26 %21
  %28:i32 = const 0x10
  %29:pred = cmp lt false false %11 %28
  cond %29 ^1 | ^2
block ^1
  %30:f64 = alu fma false false rne false false %27 %21 %18
  br ^3 %30
block ^2
  br ^3 %27
block ^3 %22:f64"#,
        );
    let module: Module = source.parse()?;
    let k = &module.kernels[0];
    let block = [45, 1, 1];
    for target in [AmdTarget::mi300x(), AmdTarget::mi350x()] {
        let p = compile(k, target, block, true)?;
        assert_eq!(p.max_grid_x(), i32::MAX as u32 / 8 / 64);
        for grid in [[1, 1, 1], [3, 1, 1]] {
            let len = 8 * grid[0] as usize * block[0] as usize;
            let mut arena = (0..3 * len / 8)
                .flat_map(|x| ((x as f64 - 7.5) / 8.).to_le_bytes())
                .collect::<Vec<_>>();
            let mut cpu = arena.clone();
            let params = pack_params(k, &[0, len as u64, 2 * len as u64])?;
            run(
                k,
                Launch {
                    grid,
                    block,
                    ..Launch::default()
                },
                &params,
                &mut cpu,
                &[],
            )?;
            p.simulate(
                grid,
                &params,
                &mut arena,
                &[(0, len), (len, len), (2 * len, len)],
            )?;
            assert_eq!(arena, cpu);
        }
    }
    Ok(())
}

#[test]
fn specialized_3d_launch_preserves_aliases_and_integer_parameters() -> Test {
    let source = PROGRAM
        .replace("0 0 16", "0 0 24")
        .replace("block ^0", "param bias i64 16 8\nblock ^0")
        .replace(
            "  %6:i32 = special tid.x",
            r#"  %30:i32 = special tid.x
  %31:i32 = special tid.y
  %32:i32 = special tid.z
  %33:i32 = special ctaid.x
  %34:i32 = special ctaid.y
  %35:i32 = special ctaid.z
  %36:i32 = special ntid.x
  %37:i32 = special ntid.y
  %38:i32 = special ntid.z
  %39:i32 = special nctaid.x
  %40:i32 = special nctaid.y
  %41:i32 = alu mad false false rne false false %35 %40 %34
  %42:i32 = alu mad false false rne false false %41 %39 %33
  %43:i32 = alu mad false false rne false false %42 %38 %32
  %44:i32 = alu mad false false rne false false %43 %37 %31
  %6:i32 = alu mad false false rne false false %44 %36 %30"#,
        )
        .replace(
            "  %14:i32 = redux add false %12 %13",
            r#"  %17:i64 = const 0x10
  %18:ptr.param = address %17
  %19:i64 = load gpu relaxed %18
  %20:i32 = cvt false false false rne false false %19
  %21:i32 = alu add false false rne false false %20 %6
  %14:i32 = alu add false false rne false false %21 %12"#,
        );
    let module: Module = source.parse()?;
    let k = &module.kernels[0];
    let launch = Launch {
        block: [3, 2, 2],
        grid: [2, 2, 2],
        ..Launch::default()
    };
    let params = pack_params(k, &[4, 4, 0])?;
    let buffers = [(0, 388)];
    let p = amd_codegen::general::compile_with_relocations(
        k,
        AmdTarget::mi350x(),
        launch,
        &params,
        &buffers,
        &[0, 8],
    )?;
    assert_eq!(p.artifact().contract().abi.args.len(), 1);
    assert_eq!(p.required_grid(), Some(launch.grid));
    let mut arena = (0..97u32).flat_map(u32::to_le_bytes).collect::<Vec<_>>();
    let mut cpu = arena.clone();
    run(k, launch, &params, &mut cpu, &[])?;
    assert!(
        p.simulate([8, 1, 1], &params, &mut arena, &buffers)
            .is_err()
    );
    p.simulate(launch.grid, &params, &mut arena, &buffers)?;
    assert_eq!(arena, cpu);
    assert_eq!(arena[384..], 191u32.to_le_bytes());
    Ok(())
}

#[test]
fn async_groups_publish_vector_payloads_at_wait() -> Test {
    let source=PROGRAM.replace("transform 0","transform 128")
        .replace("const 0x4","const 0x10")
        .replace("  %12:i32 = load gpu relaxed %11\n  %13:i32 = const 0xffffffff\n  %14:i32 = redux add false %12 %13",r#"  %17:ptr.shared = address %9
  %18:i32 = const 0xc
  = async_copy 16 size %17 %11 %18
  = async_commit
  = async_wait 0
  %19:i32 = const 0x0
  = barrier sync false true %19
  %20:v4.i32 = load cta relaxed %17
  %21:i32 = extract 0 %20
  %22:i32 = extract 1 %20
  %23:i32 = extract 2 %20
  %24:i32 = extract 3 %20
  %25:pred = cmp gt false false %21 %22
  %26:i32 = select %25 %21 %22
  %14:v4.i32 = pack %26 %24 %23 %21"#);
    let launch = Launch {
        block: [8, 1, 1],
        ..Launch::default()
    };
    let m: Module = source.parse()?;
    let k = &m.kernels[0];
    let params = pack_params(k, &[0, 128])?;
    let buffers = [(0, 128), (128, 128)];
    let target = AmdTarget::mi300x();
    let p = compile_for_launch(k, target, launch, &params, &buffers)?;
    let mut arena = (1..=64u32).flat_map(u32::to_le_bytes).collect::<Vec<_>>();
    let mut cpu = arena.clone();
    run(k, launch, &params, &mut cpu, &[])?;
    p.simulate([1; 3], &params, &mut arena, &buffers)?;
    assert_eq!(arena, cpu);
    assert_eq!(arena[132..136], [0; 4]);
    let bad: Module = source.replace("async_wait 0", "async_wait 1").parse()?;
    assert!(compile_for_launch(&bad.kernels[0], target, launch, &params, &buffers).is_err());
    Ok(())
}

#[test]
fn static_constants_are_device_inputs() -> Test {
    let source = PROGRAM
        .replace("block ^0", "data const factor 0 4 4 -\nblock ^0")
        .replace(
            "  %14:i32 = redux add false %12 %13",
            r#"  %17:ptr.const = address %0
  %18:i32 = load gpu relaxed %17
  %14:i32 = alu mul false false rne false false %12 %18"#,
        );
    let m: Module = source.parse()?;
    let k = &m.kernels[0];
    let params = pack_params(k, &[0, 32])?;
    let buffers = [(0, 32), (32, 32)];
    let launch = Launch {
        block: [8, 1, 1],
        ..Launch::default()
    };
    let p = compile_for_launch(k, AmdTarget::mi350x(), launch, &params, &buffers)?;
    for factor in [3u32, 17] {
        let mut images = kir::interp::static_memory(&m)?;
        images.constant.copy_from_slice(&factor.to_le_bytes());
        let mut arena = (1..=16u32).flat_map(u32::to_le_bytes).collect::<Vec<_>>();
        let mut cpu = arena.clone();
        run(k, launch, &params, &mut cpu, &images.constant)?;
        assert!(p.simulate([1; 3], &params, &mut arena, &buffers).is_err());
        p.simulate_with_static([1; 3], &params, &mut arena, &buffers, &images)?;
        assert_eq!(arena, cpu);
    }
    Ok(())
}

#[test]
fn volatile_shared_transfers_are_explicit_and_warp_scoped() -> Test {
    let source = include_str!("../../../examples/kir/shared_reverse.kir")
        .replace("cta relaxed", "cta volatile")
        .replace(
            "  = barrier sync false true %14",
            "  %23:i32 = const 0xffffffff\n  = warpbarrier %23",
        );
    for width in [8, 64] {
        let variant = source
            .replace("reverse 32", &format!("reverse {}", 4 * width))
            .replace("const 0x7", &format!("const 0x{:x}", width - 1));
        let m: Module = variant.parse()?;
        let k = &m.kernels[0];
        let launch = Launch {
            block: [width, 1, 1],
            ..Launch::default()
        };
        let n = width as usize * 4;
        let params = pack_params(k, &[0, n as u64])?;
        let buffers = [(0, n), (n, n)];
        for target in [AmdTarget::mi300x(), AmdTarget::mi350x()] {
            let result = compile_for_launch(k, target, launch, &params, &buffers);
            if width > 32 {
                assert!(result.is_err(), "a warp fence cannot order other warps");
                continue;
            }
            let p = result?;
            let art = p.artifact();
            let info = art.hsaco_info();
            let mut code = amd_isa::decode_program(
                target.arch(),
                &art.hsaco_bytes()[info.code_file_offset..][..info.code_bytes],
            )?;
            let index = code
                .iter()
                .position(|i| matches!(i, amd_isa::AmdInst::DsSingle { write: true, .. }))
                .ok_or("missing ds_write_b32")?;
            code.remove(index + 1);
            assert!(amd_codegen::verify_hazards(target, &art.contract().abi, &code).is_err());
            let mut arena = (0..width * 2)
                .flat_map(u32::to_le_bytes)
                .collect::<Vec<_>>();
            let mut cpu = arena.clone();
            run(k, launch, &params, &mut cpu, &[])?;
            p.simulate([1; 3], &params, &mut arena, &buffers)?;
            assert_eq!(arena, cpu);
        }
    }
    Ok(())
}

#[test]
fn linear_sampler_reuses_pixels_and_pins_header() -> Test {
    let source = PROGRAM
        .replace(
            "  %12:i32 = load gpu relaxed %11",
            "  %12:f32 = const 0x3f800000",
        )
        .replace(
            "  %14:i32 = redux add false %12 %13",
            "  %17:v4.f32 = sample tex.1d.v4.f32.f32 %2 %12\n  %14:f32 = extract 0 %17",
        );
    let m: Module = source.parse()?;
    let k = &m.kernels[0];
    let params = pack_params(k, &[0, 48])?;
    let buffers = [(0, 48), (48, 4)];
    let header = kir::texture::header(&[2], kir::texture::LINEAR, 8)?;
    let launch = Launch {
        block: [1; 3],
        ..Launch::default()
    };
    for target in [AmdTarget::mi300x(), AmdTarget::mi350x()] {
        let p = amd_codegen::general::compile_with_descriptors(
            k,
            target,
            launch,
            &params,
            &buffers,
            &[0, 8],
            &[(0, header)].into(),
        )?;
        for value in [4.0f32, -12.0] {
            let mut arena = header
                .into_iter()
                .flat_map(u32::to_le_bytes)
                .collect::<Vec<_>>();
            arena.resize(52, 0);
            arena[16..20].copy_from_slice(&value.to_le_bytes());
            let mut cpu = arena.clone();
            run(k, launch, &params, &mut cpu, &[])?;
            p.simulate([1; 3], &params, &mut arena, &buffers)?;
            assert_eq!(cpu, arena);
            assert_eq!(&arena[48..], &(value * 0.5).to_le_bytes());
            arena[12] ^= 1;
            assert!(p.simulate([1; 3], &params, &mut arena, &buffers).is_err());
        }
    }
    Ok(())
}

#[test]
fn narrow_transfers_preserve_neighbors_and_signed_values() -> Test {
    for size in [1usize, 2] {
        let ty = format!("i{}", 8 * size);
        let source=PROGRAM.replace("const 0x4",&format!("const 0x{size:x}"))
            .replace("%12:i32",&format!("%12:{ty}"))
            .replace("%14:i32 = redux add false %12 %13",&format!("%17:i32 = cvt true true false rne false false %12\n  %18:f32 = cvt true false false rne false false %17\n  %19:i32 = cvt false true false rz false false %18\n  %14:{ty} = cvt false false false rne false false %19"));
        let m: Module = source.parse()?;
        let k = &m.kernels[0];
        let launch = Launch {
            block: [7, 1, 1],
            ..Launch::default()
        };
        let params = pack_params(k, &[0, 16])?;
        let n = size * 7;
        let buffers = [(0, n), (16, n)];
        for target in [AmdTarget::mi300x(), AmdTarget::mi350x()] {
            let p = compile_for_launch(k, target, launch, &params, &buffers)?;
            let mut arena = (0..32u8).map(|x| x.wrapping_mul(47)).collect::<Vec<_>>();
            let mut cpu = arena.clone();
            run(k, launch, &params, &mut cpu, &[])?;
            p.simulate([1; 3], &params, &mut arena, &buffers)?;
            assert_eq!(cpu, arena);
            assert_eq!(&arena[..n], &arena[16..16 + n]);
            assert!(
                compile_for_launch(k, target, launch, &params, &[(0, n), (16, n - 1)]).is_err()
            );
        }
    }
    Ok(())
}

#[test]
fn guarded_stores_obey_float_comparisons_and_preserve_inactive_bytes() -> Test {
    let source = PROGRAM
        .replace("%12:i32", "%12:f32")
        .replace(
            "  %14:i32 = redux add false %12 %13",
            r#"  %17:f32 = const 0x0
  %18:pred = cmp lt false false %12 %17
  cond %18 ^1 | ^2
block ^1
  %14:f32 = alu min false false rne false false %12 %17"#,
        )
        .replace("  ret", "  br ^2\nblock ^2\n  ret");
    let m: Module = source.parse()?;
    let k = &m.kernels[0];
    let launch = Launch {
        block: [7, 1, 1],
        ..Launch::default()
    };
    let params = pack_params(k, &[0, 28])?;
    let buffers = [(0, 28), (28, 28)];
    for target in [AmdTarget::mi300x(), AmdTarget::mi350x()] {
        let p = compile_for_launch(k, target, launch, &params, &buffers)?;
        let mut values = [
            -1.0,
            1.0,
            f32::NAN,
            0.0,
            -0.0,
            f32::INFINITY,
            f32::NEG_INFINITY,
        ];
        for _ in 0..7 {
            let mut arena = values
                .into_iter()
                .flat_map(f32::to_le_bytes)
                .collect::<Vec<_>>();
            arena.resize(56, 0xa5);
            let mut cpu = arena.clone();
            run(k, launch, &params, &mut cpu, &[])?;
            p.simulate([1; 3], &params, &mut arena, &buffers)?;
            assert_eq!(cpu, arena);
            assert_eq!(
                arena[28..]
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .filter(|v| **v != [0xa5; 4])
                    .count(),
                2
            );
            values.rotate_left(1);
        }
    }
    Ok(())
}

#[test]
fn serialized_counter_needs_exclusive_zero_reset_and_ordering() -> Test {
    let source = r#"kir 1
kernel ordered 4 0 8
param out i64 0 8
data global counter 0 4 4 -
block ^0
  %0:i64 = const 0x0
  %1:ptr.param = address %0
  %2:i64 = load gpu relaxed %1
  %3:ptr.global = address %0
  %4:i32 = const 0x2
  %5:i32 = const 0x0
  %6:i32 = const 0x1
  %7:ptr.shared = address %0
  = fence gpu sc
  %8:i32 = atomic inc false gpu relaxed %3 %4
  %9:i8 = cvt false false false rne false false %8
  = store cta relaxed %7 %9
  = barrier sync false true %5
  %10:i8 = load cta relaxed %7
  %11:i32 = cvt false false false rne false false %10
  %12:pred = cmp eq false false %11 %6
  cond %12 ^1 %2 %3 %5 %11 | ^2
block ^1 %13:i64 %14:ptr.global %15:i32 %16:i32
  %17:ptr.global = address %13
  = store gpu relaxed %17 %16
  = store gpu relaxed %14 %15
  br ^2
block ^2
  ret
end
"#;
    let m: Module = source.parse()?;
    let k = &m.kernels[0];
    let launch = Launch {
        block: [1; 3],
        grid: [2, 1, 1],
        ..Launch::default()
    };
    let params = pack_params(k, &[0])?;
    let buffers = [(0, 4)];
    let target = AmdTarget::mi350x();
    let p = compile_for_launch(k, target, launch, &params, &buffers)?;
    assert_eq!(p.physical_groups(), Some(1));
    assert_eq!(p.required_grid(), Some([2, 1, 1]));
    assert!(p.requires_zero_counter());
    let mut image = kir::interp::static_memory(&m)?;
    let mut arena = [0; 4];
    image.global[0] = 1;
    assert!(
        p.simulate_with_static(launch.grid, &params, &mut arena, &buffers, &image)
            .is_err()
    );
    image.global[0] = 0;
    p.simulate_with_static(launch.grid, &params, &mut arena, &buffers, &image)?;
    let mut cpu = [0; 8];
    run(k, launch, &pack_params(k, &[4])?, &mut cpu, &[])?;
    assert_eq!(arena, 1u32.to_le_bytes());
    assert_eq!(cpu[..4], [0; 4]);
    assert_eq!(arena, cpu[4..]);
    for line in [
        "  = fence gpu sc\n",
        "  = store gpu relaxed %14 %15\n",
        "  = barrier sync false true %5\n",
    ] {
        let bad: Module = source.replace(line, "").parse()?;
        assert!(compile_for_launch(&bad.kernels[0], target, launch, &params, &buffers).is_err());
    }
    Ok(())
}

#[test]
fn guarded_printf_records_require_an_empty_log_and_preserve_static_strings() -> Test {
    let source = r#"kir 1
kernel records 0 0 0
data global fmt 0 4 1 25640a
data global __kir_printf_records 16 16388 16 -
block ^0
  %0:i64 = const 0x10
  %1:ptr.global = address %0
  %2:i32 = const 0x1
  %3:i32 = atomic add false gpu relaxed %1 %2
  %4:i32 = const 0x4
  %5:i32 = alu shl false false rne false false %3 %4
  %6:i32 = const 0x18
  %7:i32 = alu add false false rne false false %5 %6
  %8:ptr.global = address %7
  %9:i32 = special tid.x
  = store gpu relaxed %8 %9
  ret
end
"#;
    let m: Module = source.parse()?;
    let k = &m.kernels[0];
    let launch = Launch {
        block: [3, 1, 1],
        grid: [2, 1, 1],
        ..Launch::default()
    };
    let p = compile_for_launch(k, AmdTarget::mi300x(), launch, &[], &[])?;
    let mut image = kir::interp::static_memory(&m)?;
    let mut cpu = image.global.clone();
    run(k, launch, &[], &mut cpu, &[])?;
    p.simulate_with_module(launch.grid, &[], &mut [], &[], &mut image)?;
    assert_eq!(image.global, cpu);
    assert_eq!(
        kir::printf::messages(k, &cpu)?,
        ["0\n", "1\n", "2\n"].repeat(2)
    );
    assert!(
        p.simulate_with_module(launch.grid, &[], &mut [], &[], &mut image)
            .is_err()
    );
    Ok(())
}

#[test]
fn fp32_division_handles_range_signed_zeros_and_nan() -> Test {
    fp32_binary_edges("div false false rne false")?;
    fp32_binary_edges("div false false rne true")
}

#[test]
fn fp32_add_rounds_toward_zero_at_overflow_and_cancellation() -> Test {
    fp32_binary_edges("add false false rz false")
}

fn fp32_binary_edges(op: &str) -> Test {
    let source = PROGRAM
        .replace("%12:i32", "%12:f32")
        .replace("  %14:i32 = redux add false %12 %13\n", "")
        .replace(
            "  = store gpu relaxed %16 %14",
            r#"  %17:f32 = load gpu relaxed %16
  %14:f32 = alu OP false %12 %17
  = store gpu relaxed %16 %14"#,
        )
        .replace("alu OP ", &format!("alu {op} "));
    let m: Module = source.parse()?;
    let k = &m.kernels[0];
    let launch = Launch {
        block: [256, 1, 1],
        ..Launch::default()
    };
    let params = pack_params(k, &[0, 1024])?;
    let buffers = [(0, 1024), (1024, 1024)];
    let values = [
        0.,
        -0.,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        f32::from_bits(0xff800103),
        1.,
        -3.,
        2.,
        -7.,
        f32::MIN_POSITIVE,
        f32::from_bits(1),
        -f32::from_bits(3),
        f32::MAX,
        -f32::MAX,
        0.3,
    ];
    for target in [AmdTarget::mi300x(), AmdTarget::mi350x()] {
        let p = compile_for_launch(k, target, launch, &params, &buffers)?;
        let mut arena = (0..512)
            .flat_map(|i| values[if i < 256 { i / 16 } else { i % 16 }].to_le_bytes())
            .collect::<Vec<_>>();
        let mut cpu = arena.clone();
        run(k, launch, &params, &mut cpu, &[])?;
        p.simulate([1; 3], &params, &mut arena, &buffers)?;
        for (i, (a, b)) in arena
            .as_chunks::<4>()
            .0
            .iter()
            .zip(cpu.as_chunks::<4>().0)
            .enumerate()
        {
            assert_eq!(a, b, "word {i}");
        }
    }
    Ok(())
}

#[test]
fn scatter_validates_each_launch_before_writing() -> Test {
    let source=PROGRAM.replace("%14:i32 = redux add false %12 %13", "%17:i64 = cvt false false false rne false false %12\n  %18:i64 = alu mul false false rne false false %17 %8")
        .replace("%5 %9","%5 %18").replace("%16 %14","%16 %6");
    let m: Module = source.parse()?;
    let k = &m.kernels[0];
    let launch = Launch {
        block: [4, 1, 1],
        ..Launch::default()
    };
    let params = pack_params(k, &[0, 16])?;
    let buffers = [(0, 16), (16, 16)];
    for target in [AmdTarget::mi300x(), AmdTarget::mi350x()] {
        let p = compile_for_launch(k, target, launch, &params, &buffers)?;
        assert!(p.requires_index_check());
        for indices in [
            [2, 0, 1, 3],
            [3, 2, 1, 0],
            [1, 1, 0, 3],
            [0, 1, 2, 4],
            [0, 1, 2, 1 << 30],
        ] {
            let mut arena = indices
                .into_iter()
                .flat_map(u32::to_le_bytes)
                .collect::<Vec<_>>();
            arena.resize(32, 0xda);
            let mut cpu = arena.clone();
            let result = p.simulate(launch.grid, &params, &mut arena, &buffers);
            if indices[3] >= 4 || indices[0] == indices[1] {
                assert!(result.is_err());
            } else {
                result?;
                run(k, launch, &params, &mut cpu, &[])?;
            }
            assert_eq!(arena, cpu);
        }
        let alias = pack_params(k, &[0, 0])?;
        assert!(compile_for_launch(k, target, launch, &alias, &buffers).is_err());
    }
    Ok(())
}

#[test]
fn shared_subword_stores_preserve_adjacent_bytes() -> Test {
    let source = PROGRAM.replace("transform 0", "transform 512").replace(
        "  %14:i32 = redux add false %12 %13",
        r#"  %17:ptr.shared = address %9
  = store cta relaxed %17 %12
  %18:i64 = const 0x1
  %19:i64 = alu add false false rne false false %9 %18
  %20:ptr.shared = address %19
  %21:i8 = const 0xed
  = store cta relaxed %20 %21
  %22:i64 = const 0x2
  %23:i64 = alu add false false rne false false %9 %22
  %24:ptr.shared = address %23
  %25:i16 = const 0xbeef
  = store cta relaxed %24 %25
  %26:i32 = const 0x0
  = barrier sync false true %26
  %14:i32 = load cta relaxed %17"#,
    );
    let m: Module = source.parse()?;
    let k = &m.kernels[0];
    let launch = Launch {
        block: [128, 1, 1],
        ..Launch::default()
    };
    let params = pack_params(k, &[0, 512])?;
    let buffers = [(0, 512), (512, 512)];
    for target in [AmdTarget::mi300x(), AmdTarget::mi350x()] {
        let p = compile_for_launch(k, target, launch, &params, &buffers)?;
        let mut arena = (0..256u32).flat_map(u32::to_le_bytes).collect::<Vec<_>>();
        let mut cpu = arena.clone();
        run(k, launch, &params, &mut cpu, &[])?;
        p.simulate(launch.grid, &params, &mut arena, &buffers)?;
        assert_eq!(arena, cpu);
        for (i, v) in arena[512..].as_chunks::<4>().0.iter().enumerate() {
            assert_eq!(*v, [i as u8, 0xed, 0xef, 0xbe]);
        }
    }
    Ok(())
}

#[test]
fn isolated_atomic_combining_requires_an_unused_result() -> Test {
    let source=PROGRAM.replace("  = store gpu relaxed %16 %14", "  %17:ptr.global = address %5\n  %18:i32 = const 0x1\n  %19:i32 = atomic add false gpu relaxed %17 %18")
        .replace("  %14:i32 = redux add false %12 %13\n","");
    let m: Module = source.parse()?;
    let observable: Module = source
        .replace("  ret", "  = store gpu relaxed %11 %19\n  ret")
        .parse()?;
    let launch = Launch {
        block: [4, 1, 1],
        grid: [2, 1, 1],
        ..Launch::default()
    };
    let params = pack_params(&m.kernels[0], &[0, 16])?;
    let buffers = [(0, 16), (16, 4)];
    for target in [AmdTarget::mi300x(), AmdTarget::mi350x()] {
        let p = compile_for_launch(&m.kernels[0], target, launch, &params, &buffers)?;
        assert!(p.requires_exclusive_buffers());
        let mut arena = vec![0xff; 20];
        p.simulate(launch.grid, &params, &mut arena, &buffers)?;
        assert_eq!(arena[16..], 7u32.to_le_bytes());
        assert!(
            compile_for_launch(&observable.kernels[0], target, launch, &params, &buffers).is_err()
        );
    }
    Ok(())
}

#[test]
fn private_cas_requires_a_current_expected_value() -> Test {
    let source = PROGRAM
        .replace(
            "  %12:i32 = load gpu relaxed %11",
            "  = fence sys sc\n  %12:i32 = load sys acquire %11",
        )
        .replace(
            "  %14:i32 = redux add false %12 %13",
            "  %14:i32 = atomic cas false sys acquire %11 %12 %6",
        );
    let m: Module = source.parse()?;
    let stale: Module = source
        .replace("  %14:i32 =", "  = store gpu relaxed %11 %13\n  %14:i32 =")
        .parse()?;
    let launch = Launch {
        block: [4, 1, 1],
        ..Launch::default()
    };
    let params = pack_params(&m.kernels[0], &[0, 16])?;
    let buffers = [(0, 16), (16, 16)];
    for target in [AmdTarget::mi300x(), AmdTarget::mi350x()] {
        let p = compile_for_launch(&m.kernels[0], target, launch, &params, &buffers)?;
        assert!(p.requires_exclusive_buffers());
        let mut arena = (11..19u32).flat_map(u32::to_le_bytes).collect::<Vec<_>>();
        let mut cpu = arena.clone();
        run(&m.kernels[0], launch, &params, &mut cpu, &[])?;
        p.simulate(launch.grid, &params, &mut arena, &buffers)?;
        assert_eq!(arena, cpu);
        assert!(compile_for_launch(&stale.kernels[0], target, launch, &params, &buffers).is_err());
    }
    Ok(())
}

#[test]
fn integer_division_handles_signs_zero_and_overflow() -> Test {
    for op in ["div", "rem"] {
        for signed in [true, false] {
            let source=PROGRAM.replace("  %14:i32 = redux add false %12 %13\n","").replace("  = store gpu relaxed %16 %14",
                &format!("  %17:i32 = load gpu relaxed %16\n  %14:i32 = alu {op} {signed} false rne false false %12 %17\n  = store gpu relaxed %16 %14"));
            let m: Module = source.parse()?;
            let k = &m.kernels[0];
            let launch = Launch {
                block: [8, 1, 1],
                ..Launch::default()
            };
            let params = pack_params(k, &[0, 32])?;
            let buffers = [(0, 32), (32, 32)];
            let x = [i32::MIN, 42, -42, 0, -1, i32::MAX, -123, i32::MIN];
            let y = [-1, -5, 5, 0, 0, i32::MIN, -4, 2];
            let input = x
                .into_iter()
                .chain(y)
                .flat_map(i32::to_le_bytes)
                .collect::<Vec<_>>();
            let mut cpu = input.clone();
            run(k, launch, &params, &mut cpu, &[])?;
            for target in [AmdTarget::mi300x(), AmdTarget::mi350x()] {
                let p = compile_for_launch(k, target, launch, &params, &buffers)?;
                let mut arena = input.clone();
                p.simulate(launch.grid, &params, &mut arena, &buffers)?;
                assert_eq!(arena, cpu);
            }
        }
    }
    Ok(())
}

#[test]
fn wide_predicates_check_low_words_nan_and_signed_zero() -> Test {
    let a = [
        0u64,
        1 << 63,
        1,
        0x7ff0000000000001,
        (-2.0f64).to_bits(),
        u64::MAX,
        0x3ff0000000000001,
        1 << 63,
    ];
    let b = [
        1 << 63,
        0,
        2,
        1,
        (-1.0f64).to_bits(),
        u64::MAX,
        0x3ff0000000000000,
        1,
    ];
    let input = a
        .into_iter()
        .chain(b)
        .flat_map(u64::to_le_bytes)
        .collect::<Vec<_>>();
    for (ty, cmp, signed) in [
        ("i64", "lt", true),
        ("i64", "ge", false),
        ("f64", "lt", false),
        ("f64", "equ", false),
        ("f64", "ne", false),
    ] {
        let source = PROGRAM
            .replace("const 0x4", "const 0x8")
            .replace("  %12:i32 = load gpu relaxed %11", "")
            .replace("  %14:i32 = redux add false %12 %13", "")
            .replace(
                "  = store gpu relaxed %16 %14",
                &format!(
                    r#"  %17:{ty} = load gpu relaxed %11
  %18:{ty} = load gpu relaxed %16
  %19:pred = cmp {cmp} {signed} false %17 %18
  %20:i64 = select %19 %8 %0
  = store gpu relaxed %16 %20"#
                ),
            );
        let m: Module = source.parse()?;
        let k = &m.kernels[0];
        let launch = Launch {
            block: [8, 1, 1],
            ..Launch::default()
        };
        let params = pack_params(k, &[0, 64])?;
        let buffers = [(0, 64), (64, 64)];
        let mut cpu = input.clone();
        run(k, launch, &params, &mut cpu, &[])?;
        for target in [AmdTarget::mi300x(), AmdTarget::mi350x()] {
            let p = compile_for_launch(k, target, launch, &params, &buffers)?;
            let mut arena = input.clone();
            p.simulate(launch.grid, &params, &mut arena, &buffers)?;
            assert_eq!(arena, cpu);
        }
    }
    Ok(())
}

#[test]
fn shared_histogram_checks_bounds_waits_and_barriers() -> Test {
    let source = PROGRAM.replace("transform 0", "transform 512").replace(
        "  %14:i32 = redux add false %12 %13",
        r#"  %17:i32 = const 0x7f
  %18:i32 = alu and false false rne false false %12 %17
  %19:i32 = const 0x2
  %20:i32 = alu shl false false rne false false %18 %19
  %21:ptr.shared = address %20
  %22:i32 = const 0x1
  %23:i32 = atomic add false cta relaxed %21 %22
  %24:i32 = const 0x0
  = barrier sync false true %24
  %25:ptr.shared = address %9
  %14:i32 = load cta relaxed %25"#,
    );
    let m: Module = source.parse()?;
    let k = &m.kernels[0];
    let launch = Launch {
        block: [128, 1, 1],
        ..Launch::default()
    };
    let params = pack_params(k, &[0, 512])?;
    let buffers = [(0, 512), (512, 512)];
    for target in [AmdTarget::mi300x(), AmdTarget::mi350x()] {
        let p = compile_for_launch(k, target, launch, &params, &buffers)?;
        let a = p.artifact();
        let info = a.hsaco_info();
        let mut code = amd_isa::decode_program(
            target.arch(),
            &a.hsaco_bytes()[info.code_file_offset..][..info.code_bytes],
        )?;
        let index = code
            .iter()
            .position(|i| matches!(i, amd_isa::AmdInst::DsAdd { .. }))
            .ok_or("missing ds_add_u32")?;
        code.remove(index + 1);
        assert!(amd_codegen::verify_hazards(target, &a.contract().abi, &code).is_err());
        for shift in [0, 5] {
            let mut arena = (0..128u32)
                .flat_map(|i| (i << shift).to_le_bytes())
                .collect::<Vec<_>>();
            arena.resize(1024, 0xff);
            let mut cpu = arena.clone();
            run(k, launch, &params, &mut cpu, &[])?;
            p.simulate(launch.grid, &params, &mut arena, &buffers)?;
            assert_eq!(arena, cpu);
            assert_eq!(arena[512..516], (1u32 << shift).to_le_bytes());
        }
        for bad in [
            source.replace("0x7f", "0xff"),
            source.replace("  = barrier sync false true %24\n", ""),
            source.replace("relaxed %16 %14", "relaxed %16 %23"),
        ] {
            let invalid: Module = bad.parse()?;
            assert!(
                compile_for_launch(&invalid.kernels[0], target, launch, &params, &buffers).is_err()
            );
        }
    }
    Ok(())
}

#[test]
fn nested_traps_discard_the_entire_dispatch() -> Test {
    let source = PROGRAM.replace(
        "  %14:i32 = redux add false %12 %13",
        r#"  %17:i32 = const 0x7
  %18:pred = cmp ge false false %12 %17
  cond %18 ^1 | ^3
block ^1
  %19:i32 = const 0x8
  %20:pred = cmp ne false false %12 %19
  cond %20 ^2 | ^3
block ^2
  = trap
  br ^3
block ^3
  %14:i32 = alu add true false rne false false %12 %6"#,
    );
    let launch = Launch {
        block: [4, 1, 1],
        grid: [2, 1, 1],
        ..Launch::default()
    };
    // Use one output per global thread, including a fault in the second CTA.
    let m:Module=source.replace("  %6:i32 = special tid.x", "  %21:i32 = special tid.x\n  %22:i32 = special ntid.x\n  %23:i32 = special ctaid.x\n  %6:i32 = alu mad true false rne false false %22 %23 %21").parse()?;
    let k = &m.kernels[0];
    let params = pack_params(k, &[0, 32])?;
    let buffers = [(0, 32), (32, 32)];
    for target in [AmdTarget::mi300x(), AmdTarget::mi350x()] {
        let p = compile_for_launch(k, target, launch, &params, &buffers)?;
        assert_eq!(p.fault_bytes(), 32);
        for n in [8, 7] {
            let mut arena = (0..7u32)
                .chain([n])
                .flat_map(u32::to_le_bytes)
                .collect::<Vec<_>>();
            arena.resize(64, 0xab);
            let mut cpu = arena.clone();
            let result = p.simulate(launch.grid, &params, &mut arena, &buffers);
            if n == 8 {
                result?;
                run(k, launch, &params, &mut cpu, &[])?;
            } else {
                assert!(result.is_err_and(|e| e.contains("trapped")));
            }
            assert_eq!(arena, cpu);
        }
    }
    Ok(())
}

#[test]
fn large_lds_prologue_reserves_enough_pages_for_each_group() -> Test {
    let source = include_str!("../../../examples/kir/shared_reverse.kir")
        .replace("reverse 32", "reverse 20000")
        .replace("cta relaxed", "cta volatile");
    let m: Module = source.parse()?;
    let k = &m.kernels[0];
    let launch = Launch {
        block: [8, 1, 1],
        ..Launch::default()
    };
    let params = pack_params(k, &[0, 32])?;
    let buffers = [(0, 32), (32, 32)];
    for target in [AmdTarget::mi300x(), AmdTarget::mi350x()] {
        let p = compile_for_launch(k, target, launch, &params, &buffers)?;
        assert_eq!(p.artifact().report().lds_bytes, 24576);
        let mut arena = (0..16u32).flat_map(u32::to_le_bytes).collect::<Vec<_>>();
        let mut cpu = arena.clone();
        run(k, launch, &params, &mut cpu, &[])?;
        p.simulate([1; 3], &params, &mut arena, &buffers)?;
        assert_eq!(arena, cpu);
    }
    Ok(())
}

#[test]
fn affine_groups_prove_bounds_and_disjoint_writes_across_large_grids() -> Test {
    let source = include_str!("../../../examples/kir/shared_reverse.kir")
        .replace(
            "  %7:i64 = cvt false false false rne false false %6",
            r#"  %23:i32 = special ctaid.x
  %24:i32 = special ntid.x
  %25:i32 = alu mul false false rne false false %23 %24
  %26:i32 = alu add false false rne false false %25 %6
  %7:i64 = cvt false false false rne false false %26"#,
        )
        .replace(
            "  %13:ptr.shared = address %9",
            r#"  %27:i64 = cvt false false false rne false false %6
  %28:i64 = alu mul false false rne false false %27 %8
  %13:ptr.shared = address %28"#,
        );
    let m: Module = source.parse()?;
    let k = &m.kernels[0];
    let launch = Launch {
        block: [8, 1, 1],
        grid: [513, 1, 1],
        ..Launch::default()
    };
    let n = 513 * 8 * 4;
    let params = pack_params(k, &[0, n as u64])?;
    let buffers = [(0, n), (n, n)];
    let target = AmdTarget::mi350x();
    let p = compile_for_launch(k, target, launch, &params, &buffers)?;
    assert_eq!(p.physical_groups(), Some(513));
    let mut arena = (0..8208u32).flat_map(u32::to_le_bytes).collect::<Vec<_>>();
    let mut cpu = arena.clone();
    run(k, launch, &params, &mut cpu, &[])?;
    p.simulate(launch.grid, &params, &mut arena, &buffers)?;
    assert_eq!(arena, cpu);
    assert!(compile_for_launch(k, target, launch, &params, &[(0, n), (n, n - 4)]).is_err());
    let conflict: Module = source.replace("special ntid.x", "const 0x7").parse()?;
    assert!(compile_for_launch(&conflict.kernels[0], target, launch, &params, &buffers).is_err());
    Ok(())
}

#[test]
fn padded_workgroup_restores_exec_for_barrier_and_masks_stores() -> Test {
    let source = include_str!("../../../examples/kir/shared_reverse.kir")
        .replace("reverse 32", "reverse 384")
        .replace("cta relaxed", "cta volatile")
        .replace("const 0x7", "const 0x5f");
    let m: Module = source.parse()?;
    let k = &m.kernels[0];
    let launch = Launch {
        block: [96, 1, 1],
        ..Launch::default()
    };
    let params = pack_params(k, &[0, 384])?;
    let buffers = [(0, 384), (384, 384)];
    for target in [AmdTarget::mi300x(), AmdTarget::mi350x()] {
        let p = compile_for_launch(k, target, launch, &params, &buffers)?;
        let mut arena = (0..192u32).flat_map(u32::to_le_bytes).collect::<Vec<_>>();
        let mut cpu = arena.clone();
        run(k, launch, &params, &mut cpu, &[])?;
        p.simulate(launch.grid, &params, &mut arena, &buffers)?;
        assert_eq!(arena, cpu);
    }
    Ok(())
}

#[test]
fn isolated_word_operations_preserve_old_value_and_reject_peer_writes() -> Test {
    for instruction in [
        "atomic cas false gpu relaxed %11 %6 %13",
        "atomic min true sys relaxed %11 %6",
        "atomic max true gpu relaxed %11 %6",
        "atomic inc false gpu relaxed %11 %6",
        "atomic dec false sys relaxed %11 %6",
        "atomic exch false gpu relaxed %11 %6",
        "atomic xor false sys relaxed %11 %6",
    ] {
        let src = PROGRAM.replace("redux add false %12 %13", instruction);
        let m: Module = src.parse()?;
        let k = &m.kernels[0];
        let launch = Launch {
            block: [4, 1, 1],
            ..Launch::default()
        };
        let params = pack_params(k, &[0, 16])?;
        let buffers = [(0, 16), (16, 16)];
        let conflict: Module = src.replace("address %10", "address %2").parse()?;
        for target in [AmdTarget::mi300x(), AmdTarget::mi350x()] {
            let p = compile_for_launch(k, target, launch, &params, &buffers)?;
            assert!(p.requires_exclusive_buffers());
            let mut arena = [0, 1, u32::MAX, 2, 4, 4, 4, 4]
                .into_iter()
                .flat_map(u32::to_le_bytes)
                .collect::<Vec<_>>();
            let mut cpu = arena.clone();
            run(k, launch, &params, &mut cpu, &[])?;
            p.simulate(launch.grid, &params, &mut arena, &buffers)?;
            assert_eq!(arena, cpu, "{instruction}");
            assert!(
                compile_for_launch(&conflict.kernels[0], target, launch, &params, &buffers)
                    .is_err()
            );
        }
    }
    Ok(())
}

#[test]
fn bit_counts_distinguish_zero_and_signed_leading_bits() -> Test {
    for op in [
        "clz false",
        "popc false",
        "bfind true",
        "bfind_shift false",
        "bfind_shift true",
    ] {
        let src = PROGRAM.replace(
            "redux add false %12 %13",
            &format!("alu {op} false rne false false %12"),
        );
        let m: Module = src.parse()?;
        let k = &m.kernels[0];
        let launch = Launch {
            block: [8, 1, 1],
            ..Launch::default()
        };
        let params = pack_params(k, &[0, 32])?;
        let buffers = [(0, 32), (32, 32)];
        let p = compile_for_launch(k, AmdTarget::mi350x(), launch, &params, &buffers)?;
        let mut arena = [
            0,
            1,
            u32::MAX,
            0x80000000,
            0x7fffffff,
            0x01010101,
            0xaaaaaaaa,
            0xffff0000,
        ]
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect::<Vec<_>>();
        arena.resize(64, 0);
        let mut cpu = arena.clone();
        run(k, launch, &params, &mut cpu, &[])?;
        p.simulate(launch.grid, &params, &mut arena, &buffers)?;
        assert_eq!(arena, cpu, "{op}");
    }
    Ok(())
}

#[test]
fn mipmap_reuses_payload_and_rejects_bad_handles_and_tables() -> Test {
    let source = PROGRAM
        .replace(
            "  %12:i32 = load gpu relaxed %11",
            "  %12:i64 = load gpu relaxed %11",
        )
        .replace(
            "  %14:i32 = redux add false %12 %13",
            r#"  %18:f32 = const 0x0
  %17:v4.f32 = sample tex.level.2d.v4.f32.f32 %12 %18 %18 %18
  %14:f32 = extract 0 %17"#,
        );
    let m: Module = source.parse()?;
    let k = &m.kernels[0];
    let params = pack_params(k, &[56, 64])?;
    let buffers = [(0, 52), (56, 8), (64, 4)];
    let header = kir::texture::header(&[1, 1], kir::texture::NORMALIZED, 4)?;
    let root = [1, 0, 0, kir::texture::MIP_TAG];
    let headers = [(0, root), (20, header)].into();
    let launch = Launch {
        block: [1; 3],
        ..Launch::default()
    };
    for target in [AmdTarget::mi300x(), AmdTarget::mi350x()] {
        let p = amd_codegen::general::compile_with_descriptors(
            k,
            target,
            launch,
            &params,
            &buffers,
            &[0, 8],
            &headers,
        )?;
        assert_eq!(p.fault_bytes(), 4);
        let mut arena = root
            .into_iter()
            .chain([20])
            .chain(header)
            .flat_map(u32::to_le_bytes)
            .collect::<Vec<_>>();
        arena.resize(68, 0);
        for x in [5f32, -2.5] {
            arena[36..40].copy_from_slice(&x.to_le_bytes());
            let mut cpu = arena.clone();
            run(k, launch, &params, &mut cpu, &[])?;
            p.simulate(launch.grid, &params, &mut arena, &buffers)?;
            assert_eq!(arena, cpu);
            assert_eq!(arena[64..68], x.to_le_bytes());
        }
        for index in [16, 20, 56, 60] {
            let mut invalid = arena.clone();
            invalid[index] ^= 1;
            invalid[64..].fill(42);
            let before = invalid.clone();
            assert!(
                p.simulate(launch.grid, &params, &mut invalid, &buffers)
                    .is_err()
            );
            assert_eq!(invalid, before);
        }
    }
    Ok(())
}

#[test]
fn binary64_division_and_extrema_cover_subnormal_ties_and_special_values() -> Test {
    let edge = [
        0,
        1 << 63,
        1,
        3,
        1 << 52,
        (1 << 52) - 1,
        (1 << 52) + 1,
        0x3ff0000000000001,
        f64::MAX.to_bits(),
        f64::INFINITY.to_bits(),
        f64::NEG_INFINITY.to_bits(),
        0x7ff0000000000001,
        (-1.0f64).to_bits(),
        2f64.to_bits(),
        3f64.to_bits(),
        0.5f64.to_bits(),
    ];
    let mut pairs = edge
        .iter()
        .flat_map(|&x| edge.map(|y| (x, y)))
        .collect::<Vec<_>>();
    let mut seed = 0x5ca1ab1eu64;
    let mut next = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        seed
    };
    pairs.extend((0..256).map(|_| (next(), next())));
    let input = pairs
        .iter()
        .map(|p| p.0)
        .chain(pairs.iter().map(|p| p.1))
        .flat_map(u64::to_le_bytes)
        .collect::<Vec<_>>();
    for op in ["div", "max", "min"] {
        let source=PROGRAM.replace("const 0x4","const 0x8")
            .replace("  %12:i32 = load gpu relaxed %11","  %12:f64 = load gpu relaxed %11")
            .replace("  %14:i32 = redux add false %12 %13","")
            .replace("  = store gpu relaxed %16 %14",&format!("  %17:f64 = load gpu relaxed %16\n  %14:f64 = alu {op} false false rne false false %12 %17\n  = store gpu relaxed %16 %14"));
        let m: Module = source.parse()?;
        let k = &m.kernels[0];
        let n = 8 * pairs.len();
        let launch = Launch {
            block: [pairs.len() as u32, 1, 1],
            ..Launch::default()
        };
        let params = pack_params(k, &[0, n as u64])?;
        let buffers = [(0, n), (n, n)];
        let mut cpu = input.clone();
        run(k, launch, &params, &mut cpu, &[])?;
        for target in [AmdTarget::mi300x(), AmdTarget::mi350x()] {
            let p = compile_for_launch(k, target, launch, &params, &buffers)?;
            let mut arena = input.clone();
            p.simulate(launch.grid, &params, &mut arena, &buffers)?;
            for (j, &(x, y)) in pairs.iter().enumerate() {
                let at = n + 8 * j;
                let bits = u64::from_le_bytes(arena[at..at + 8].try_into()?);
                assert_eq!(
                    bits,
                    u64::from_le_bytes(cpu[at..at + 8].try_into()?),
                    "{op} {x:x} {y:x}"
                );
                if op == "div" {
                    let reference = f64::from_bits(x) / f64::from_bits(y);
                    assert_eq!(
                        bits,
                        if reference.is_nan() {
                            0x7ff8000000000000
                        } else {
                            reference.to_bits()
                        }
                    );
                }
            }
        }
    }
    Ok(())
}

#[test]
fn dynamic_private_arrays_are_lane_local_and_checked_before_writeback() -> Test {
    let source = PROGRAM.replace("transform 0 0", "transform 0 256").replace(
        "  %14:i32 = redux add false %12 %13",
        r#"  %17:ptr.local = address %0
  = store gpu relaxed %17 %6
  %18:i64 = cvt false false false rne false false %12
  %19:ptr.local = address %18
  %14:i32 = load gpu relaxed %19"#,
    );
    let m: Module = source.parse()?;
    let k = &m.kernels[0];
    let params = pack_params(k, &[0, 16])?;
    let buffers = [(0, 16), (16, 16)];
    let launch = Launch {
        block: [4, 1, 1],
        ..Launch::default()
    };
    for target in [AmdTarget::mi300x(), AmdTarget::mi350x()] {
        let p = compile_for_launch(k, target, launch, &params, &buffers)?;
        assert_eq!(p.fault_bytes(), 16);
        let mut arena = [252u32, 0, 0, 0, 42, 42, 42, 42]
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect::<Vec<_>>();
        let mut cpu = arena.clone();
        run(k, launch, &params, &mut cpu, &[])?;
        p.simulate(launch.grid, &params, &mut arena, &buffers)?;
        assert_eq!(arena, cpu);
        for bad in [2u32, 256, u32::MAX] {
            arena[..4].copy_from_slice(&bad.to_le_bytes());
            arena[16..].fill(42);
            let before = arena.clone();
            assert!(
                p.simulate(launch.grid, &params, &mut arena, &buffers)
                    .is_err()
            );
            assert_eq!(arena, before);
        }
    }
    Ok(())
}

#[test]
fn indirect_lds_checks_cross_wave_writers_and_resets_at_barrier() -> Test {
    let source = PROGRAM.replace("transform 0 0", "transform 512 0").replace(
        "  %14:i32 = redux add false %12 %13",
        r#"  %17:ptr.shared = address %12
  = store cta volatile %17 %6
  %18:i32 = const 0x0
  = barrier sync false true %18
  %19:ptr.shared = address %9
  %14:i32 = load cta volatile %19"#,
    );
    let m: Module = source.parse()?;
    let k = &m.kernels[0];
    let params = pack_params(k, &[0, 512])?;
    let buffers = [(0, 512), (512, 512)];
    let launch = Launch {
        block: [128, 1, 1],
        ..Launch::default()
    };
    for target in [AmdTarget::mi300x(), AmdTarget::mi350x()] {
        let p = compile_for_launch(k, target, launch, &params, &buffers)?;
        assert!(p.requires_lds_audit());
        let mut input = (0..128u32)
            .map(|i| (i ^ 64) * 4)
            .flat_map(u32::to_le_bytes)
            .collect::<Vec<_>>();
        input.resize(1024, 0xa5);
        let mut cpu = input.clone();
        let mut arena = input.clone();
        run(k, launch, &params, &mut cpu, &[])?;
        p.simulate(launch.grid, &params, &mut arena, &buffers)?;
        assert_eq!(arena, cpu);
        // A warp fence publishes a permutation within each half wave,
        // but cannot substitute for a block fence across warps.
        let warp_src = source.replace(
            "  = barrier sync false true %18",
            "  %23:i32 = const 0xffffffff\n  = warpbarrier %23",
        );
        let warp_mod: Module = warp_src.parse()?;
        let warp = &warp_mod.kernels[0];
        let q = compile_for_launch(warp, target, launch, &params, &buffers)?;
        for delta in [1u32, 31, 32, 64] {
            let mut permuted = (0..128u32)
                .map(|i| (i ^ delta) * 4)
                .flat_map(u32::to_le_bytes)
                .collect::<Vec<_>>();
            permuted.resize(1024, 0xa5);
            let mut expected = permuted.clone();
            let result = q.simulate(launch.grid, &params, &mut permuted, &buffers);
            if delta < 32 {
                result?;
                run(warp, launch, &params, &mut expected, &[])?;
            } else {
                assert!(
                    result
                        .expect_err("cross-warp read")
                        .contains("unordered LDS")
                );
            }
            assert_eq!(permuted, expected);
        }
        for bad in [0u32, 1, 512, u32::MAX] {
            let mut invalid = input.clone();
            invalid[..4].copy_from_slice(&bad.to_le_bytes());
            let before = invalid.clone();
            let e = p
                .simulate(launch.grid, &params, &mut invalid, &buffers)
                .expect_err("invalid scatter");
            if bad == 0 {
                assert!(e.contains("unordered LDS"), "{e}");
            }
            assert_eq!(invalid, before);
        }
    }
    Ok(())
}

#[test]
fn packed_half_fma_preserves_tiny_tie_breakers_and_subnormals() -> Test {
    let source = PROGRAM.replace(
        "  %14:i32 = redux add false %12 %13",
        r#"  %17:i32 = const 0x3e003e00
  %18:i32 = const 0x80010001
  %19:v2.f16 = bitcast %12
  %20:v2.f16 = bitcast %17
  %21:v2.f16 = bitcast %18
  %22:v2.f16 = alu fma false false rne false false %19 %20 %21
  %14:i32 = bitcast %22"#,
    );
    let module: Module = source.parse()?;
    let k = &module.kernels[0];
    let launch = Launch {
        block: [256, 1, 1],
        ..Launch::default()
    };
    let params = pack_params(k, &[0, 1024])?;
    let buffers = [(0, 1024), (1024, 1024)];
    let mut input = (0..256u32)
        .flat_map(|i| {
            match i {
                0 => 0x3c01_3c01u32,
                1 => 0,
                _ => i.wrapping_mul(0x9e37_79b9),
            }
            .to_le_bytes()
        })
        .collect::<Vec<_>>();
    input.resize(2048, 0);
    let mut cpu = input.clone();
    run(k, launch, &params, &mut cpu, &[])?;
    assert_eq!(&cpu[1024..1028], &0x3e01_3e02u32.to_le_bytes());
    assert_eq!(&cpu[1028..1032], &0x8001_0001u32.to_le_bytes());
    for target in [AmdTarget::mi300x(), AmdTarget::mi350x()] {
        let p = compile_for_launch(k, target, launch, &params, &buffers)?;
        let mut got = input.clone();
        p.simulate([1; 3], &params, &mut got, &buffers)?;
        assert_eq!(got, cpu);
    }
    Ok(())
}

#[test]
fn masked_scatter_checks_only_active_destinations_before_publication() -> Test {
    let source = PROGRAM
        .replace(
            "  %14:i32 = redux add false %12 %13",
            r#"  %17:i64 = cvt false false false rne false false %12
  %18:i64 = alu mul false false rne false false %17 %8"#,
        )
        .replace("%5 %9", "%5 %18")
        .replace(
            "  = store gpu relaxed %16 %14",
            r#"  %19:pred = cmp ne false false %12 %13
  cond %19 ^1 | ^2
block ^1
  = store gpu relaxed %16 %6
  br ^2
block ^2"#,
        );
    let m: Module = source.parse()?;
    let k = &m.kernels[0];
    let launch = Launch {
        block: [4, 1, 1],
        ..Launch::default()
    };
    let params = pack_params(k, &[0, 16])?;
    let buffers = [(0, 16), (16, 16)];
    for target in [AmdTarget::mi300x(), AmdTarget::mi350x()] {
        let p = compile_for_launch(k, target, launch, &params, &buffers)?;
        assert!(p.requires_scatter_audit());
        assert_eq!(p.fault_bytes(), 16);
        for (indices, ok) in [
            ([1, u32::MAX, 0, 3], true),
            ([1, 1, 0, 3], false),
            ([1, 1 << 30, 0, 3], false),
        ] {
            let mut arena = indices
                .into_iter()
                .flat_map(u32::to_le_bytes)
                .collect::<Vec<_>>();
            arena.resize(32, 0xda);
            let mut expected = arena.clone();
            if ok {
                run(k, launch, &params, &mut expected, &[])?;
            }
            let result = p.simulate(launch.grid, &params, &mut arena, &buffers);
            assert_eq!(result.is_ok(), ok);
            assert_eq!(arena, expected);
        }
    }
    Ok(())
}

#[test]
fn paired_vote_combines_active_lanes_across_both_logical_blocks() -> Test {
    let source = PROGRAM
        .replace(
            "  %7:i64 = cvt false false false rne false false %6",
            r#"  %20:i32 = special ctaid.x
  %21:i32 = special ntid.x
  %22:i32 = alu mad true false rne false false %20 %21 %6
  %7:i64 = cvt false false false rne false false %22"#,
        )
        .replace("  %14:i32 = redux add false %12 %13\n", "")
        .replace(
            "  %16:ptr.global = address %15\n  = store gpu relaxed %16 %14",
            r#"  %16:ptr.global = address %5
  %17:pred = cmp eq false false %12 %13
  cond %17 ^1 | ^2
block ^1
  %18:i32 = const 0x3
  %19:i32 = atomic add false gpu relaxed %16 %18
  br ^2
block ^2"#,
        );
    let m: Module = source.parse()?;
    let k = &m.kernels[0];
    let launch = Launch {
        grid: [2, 1, 1],
        block: [32, 1, 1],
        ..Launch::default()
    };
    let params = pack_params(k, &[0, 256])?;
    let buffers = [(0, 256), (256, 4)];
    for target in [AmdTarget::mi300x(), AmdTarget::mi350x()] {
        let p = compile_for_launch(k, target, launch, &params, &buffers)?;
        assert!(p.requires_exclusive_buffers());
        assert_eq!(p.physical_groups(), Some(1));
        for mask in [0u64, 1 << 63, 0x80000001_00000008, u64::MAX] {
            let mut arena = (0..64)
                .flat_map(|i| if mask & (1 << i) != 0 { u32::MAX } else { 0 }.to_le_bytes())
                .collect::<Vec<_>>();
            arena.extend_from_slice(&u32::MAX.to_le_bytes());
            let mut expected = arena.clone();
            run(k, launch, &params, &mut expected, &[])?;
            p.simulate(launch.grid, &params, &mut arena, &buffers)?;
            assert_eq!(arena, expected);
            assert_eq!(
                &arena[256..],
                &u32::MAX.wrapping_add(mask.count_ones() * 3).to_le_bytes()
            );
        }
    }
    Ok(())
}

#[test]
fn trigonometric_reduction_checks_quadrants_and_rejects_large_arguments() -> Test {
    for op in ["sin", "cos"] {
        let source = PROGRAM.replace("%12:i32", "%12:f32").replace(
            "%14:i32 = redux add false %12 %13",
            &format!("%14:f32 = alu {op} false false rne false false %12"),
        );
        let m: Module = source.parse()?;
        let k = &m.kernels[0];
        let launch = Launch {
            block: [256, 1, 1],
            ..Launch::default()
        };
        let params = pack_params(k, &[0, 1024])?;
        let buffers = [(0, 1024), (1024, 1024)];
        let mut input = (0..256)
            .flat_map(|j| {
                match j {
                    0 => -0.0f32,
                    1 => f32::from_bits(1),
                    2 => -1_048_576.,
                    3 => 1_048_576.,
                    4 => f32::INFINITY,
                    5 => f32::NAN,
                    6..=128 => (j - 64) as f32 * std::f32::consts::FRAC_PI_2,
                    _ => (j as f32 - 200.) * 1177.123,
                }
                .to_le_bytes()
            })
            .collect::<Vec<_>>();
        input.resize(2048, 0xda);
        let mut expected = input.clone();
        run(k, launch, &params, &mut expected, &[])?;
        for target in [AmdTarget::mi300x(), AmdTarget::mi350x()] {
            let p = compile_for_launch(k, target, launch, &params, &buffers)?;
            let mut arena = input.clone();
            p.simulate(launch.grid, &params, &mut arena, &buffers)?;
            assert_eq!(arena, expected);
            arena[..4].copy_from_slice(&1_048_577f32.to_le_bytes());
            let saved = arena.clone();
            assert!(
                p.simulate(launch.grid, &params, &mut arena, &buffers)
                    .is_err()
            );
            assert_eq!(saved, arena);
        }
    }
    Ok(())
}

#[test]
fn directed_fma_corrects_tiny_residuals_overflow_and_exact_cancellation() -> Test {
    let source = PROGRAM
        .replace("%12:i32", "%12:f32")
        .replace("  %14:i32 = redux add false %12 %13\n", "")
        .replace(
            "  = store gpu relaxed %16 %14",
            r#"  %17:f32 = load gpu relaxed %16
  %18:f32 = const 0x40000000
  %14:f32 = alu fma false false rm false false %12 %18 %17
  = store gpu relaxed %16 %14"#,
        );
    let m: Module = source.parse()?;
    let k = &m.kernels[0];
    let launch = Launch {
        block: [256, 1, 1],
        ..Launch::default()
    };
    let params = pack_params(k, &[0, 1024])?;
    let buffers = [(0, 1024), (1024, 1024)];
    let edge = [
        0.,
        -0.,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        f32::from_bits(1),
        -f32::from_bits(1),
        1.,
        -1.,
        2.,
        -2.,
        f32::MAX,
        -f32::MAX,
        0.25,
        0.125,
        -0.5,
    ];
    let input = (0..512)
        .flat_map(|i| edge[if i < 256 { i / 16 } else { i % 16 }].to_le_bytes())
        .collect::<Vec<_>>();
    let mut expected = input.clone();
    run(k, launch, &params, &mut expected, &[])?;
    for target in [AmdTarget::mi300x(), AmdTarget::mi350x()] {
        let p = compile_for_launch(k, target, launch, &params, &buffers)?;
        let mut arena = input.clone();
        p.simulate(launch.grid, &params, &mut arena, &buffers)?;
        for (i, (a, b)) in arena
            .as_chunks::<4>()
            .0
            .iter()
            .zip(expected.as_chunks::<4>().0)
            .enumerate()
        {
            assert_eq!(a, b, "word {i}");
        }
    }
    Ok(())
}

#[test]
fn virtual_clock_is_converged_and_checked_against_reference_issues() -> Test {
    let source = PROGRAM.replace(
        "  %14:i32 = redux add false %12 %13",
        r#"  %17:i64 = special clock64
  %14:i32 = cvt false false false rne false false %17"#,
    );
    let module: Module = source.parse()?;
    let k = &module.kernels[0];
    let params = pack_params(k, &[0, 128])?;
    let buffers = [(0, 128), (128, 128)];
    let launch = Launch {
        block: [32, 1, 1],
        ..Launch::default()
    };
    let mut cpu = vec![0; 256];
    let steps = kir::interp::run_counted(
        k,
        launch,
        &params,
        &mut cpu,
        &[],
        kir::interp::FloatMode::Ptx,
    )?;
    assert_eq!(steps, 20);
    assert_eq!(&cpu[128..132], &15u32.to_le_bytes());
    for target in [AmdTarget::mi300x(), AmdTarget::mi350x()] {
        let p = compile_for_launch(k, target, launch, &params, &buffers)?;
        assert_eq!(p.virtual_ticks(), Some(steps as u32));
        let mut got = vec![0; 256];
        p.simulate(launch.grid, &params, &mut got, &buffers)?;
        assert_eq!(got, cpu);
        for bad in [
            Launch {
                block: [64, 1, 1],
                ..launch
            },
            Launch {
                step_limit: steps - 1,
                ..launch
            },
        ] {
            assert!(compile_for_launch(k, target, bad, &params, &buffers).is_err());
        }
    }
    Ok(())
}

#[test]
fn volatile_poll_requires_the_first_read_to_be_ready() -> Test {
    let source = r#"kir 1
kernel ready 0 0 8
param x i64 0 8
block ^0
  %0:i64 = const 0x0
  %1:ptr.param = address %0
  %2:i64 = load gpu relaxed %1
  br ^1
block ^1
  %3:ptr.global = address %2
  %4:i32 = load gpu volatile %3
  %5:i32 = const 0x0
  %6:pred = cmp eq true false %4 %5
  cond %6 ^1 | ^2
block ^2
  ret
end
"#;
    let module: Module = source.parse()?;
    let k = &module.kernels[0];
    let launch = Launch {
        block: [32, 1, 1],
        ..Launch::default()
    };
    let params = pack_params(k, &[0])?;
    let buffers = [(0, 4)];
    for target in [AmdTarget::mi300x(), AmdTarget::mi350x()] {
        let p = compile_for_launch(k, target, launch, &params, &buffers)?;
        assert!(p.requires_exclusive_buffers());
        for v in [0u32, 1, 0x80000000] {
            let mut arena = v.to_le_bytes();
            let result = p.simulate(launch.grid, &params, &mut arena, &buffers);
            assert_eq!(result.is_ok(), v != 0);
            assert_eq!(arena, v.to_le_bytes());
        }
    }
    Ok(())
}

#[test]
fn masked_pointer_chase_rejects_cycles_and_invalid_wide_offsets() -> Test {
    let source = PROGRAM.replace(
        "  %14:i32 = redux add false %12 %13",
        r#"  br ^1 %12
block ^1 %17:i32
  %18:i64 = cvt false false false rne false false %17
  %19:i32 = const 0x2
  %20:i64 = alu shl false false rne false false %18 %19
  %21:i64 = alu add true false rne false false %2 %20
  %22:ptr.global = address %21
  %23:i32 = load gpu relaxed %22
  %24:pred = cmp ne true false %17 %23
  cond %24 ^1 %23 | ^2 %17
block ^2 %14:i32"#,
    );
    let module: Module = source.parse()?;
    let k = &module.kernels[0];
    let params = pack_params(k, &[0, 16])?;
    let buffers = [(0, 16), (16, 16)];
    let launch = Launch {
        block: [4, 1, 1],
        ..Launch::default()
    };
    for target in [AmdTarget::mi300x(), AmdTarget::mi350x()] {
        let p = compile_for_launch(k, target, launch, &params, &buffers)?;
        assert_eq!(p.fault_bytes(), 16);
        for (indexes, ok) in [
            ([0, 0, 1, 2], true),
            ([1, 0, 2, 3], false),
            ([0, 1, 2, 1 << 30], false),
            ([3, 1, 1, 3], true),
        ] {
            let mut arena = indexes
                .into_iter()
                .flat_map(u32::to_le_bytes)
                .collect::<Vec<_>>();
            arena.resize(32, 0xdd);
            let mut reference = arena.clone();
            if ok {
                run(k, launch, &params, &mut reference, &[])?;
            }
            let result = p.simulate(launch.grid, &params, &mut arena, &buffers);
            assert_eq!(result.is_ok(), ok);
            assert_eq!(arena, reference);
        }
    }
    Ok(())
}

#[test]
fn runtime_sampler_clamps_interpolates_and_rejects_nonfinite_inputs() -> Test {
    let source = PROGRAM
        .replace("false %2 %9", "false %5 %9")
        .replace(
            "  %12:i32 = load gpu relaxed %11",
            "  %12:f32 = load gpu relaxed %11",
        )
        .replace(
            "  %14:i32 = redux add false %12 %13",
            "  %17:v4.f32 = sample tex.1d.v4.f32.f32 %2 %12\n  %14:f32 = extract 0 %17",
        );
    let m: Module = source.parse()?;
    let k = &m.kernels[0];
    let params = pack_params(k, &[0, 48])?;
    let buffers = [(0, 48), (48, 16)];
    let header = kir::texture::header(&[2], kir::texture::NORMALIZED | kir::texture::LINEAR, 8)?;
    let launch = Launch {
        block: [4, 1, 1],
        ..Launch::default()
    };
    for target in [AmdTarget::mi300x(), AmdTarget::mi350x()] {
        let p = amd_codegen::general::compile_with_descriptors(
            k,
            target,
            launch,
            &params,
            &buffers,
            &[0, 8],
            &[(0, header)].into(),
        )?;
        let mut data = header
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect::<Vec<_>>();
        data.resize(48, 0);
        data[16..20].copy_from_slice(&2f32.to_le_bytes());
        data[32..36].copy_from_slice(&10f32.to_le_bytes());
        for v in [0.5f32, 0.375, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut arena = data.clone();
            arena.extend([-1.0, 0.25, v, 1.5].into_iter().flat_map(f32::to_le_bytes));
            let mut expected = arena.clone();
            let result = p.simulate([1; 3], &params, &mut arena, &buffers);
            if v.is_finite() {
                result?;
                run(k, launch, &params, &mut expected, &[])?;
                assert_eq!(&arena[56..60], &(2.0 + (v - 0.25) * 16.).to_le_bytes());
            } else {
                assert!(result.is_err());
            }
            assert_eq!(arena, expected);
        }
    }
    Ok(())
}

#[test]
fn launch_bounded_loop_under_runtime_guard_preserves_inactive_lanes() -> Test {
    let source = PROGRAM
        .replace(
            "  %14:i32 = redux add false %12 %13",
            r#"  %17:i32 = const 0x0
  %18:pred = cmp eq false false %12 %17
  cond %18 ^4 | ^1 %17 %12 %6 %5 %9
block ^1 %19:i32 %20:i32 %21:i32 %22:i64 %23:i64
  %24:i32 = const 0x1
  %25:i32 = alu add false false rne false false %19 %24
  %26:i32 = alu add false false rne false false %20 %24
  %27:pred = cmp lt false false %25 %21
  cond %27 ^2 %25 %26 %21 %22 %23 | ^3 %26 %22 %23
block ^2 %28:i32 %29:i32 %30:i32 %31:i64 %32:i64
  br ^1 %28 %29 %30 %31 %32
block ^3 %14:i32 %33:i64 %34:i64"#,
        )
        .replace("false %5 %9", "false %33 %34")
        .replace("  ret", "  br ^4\nblock ^4\n  ret");
    let module: Module = source.parse()?;
    let k = &module.kernels[0];
    let launch = Launch {
        block: [4, 1, 1],
        ..Launch::default()
    };
    let params = pack_params(k, &[0, 16])?;
    let buffers = [(0, 16), (16, 16)];
    for target in [AmdTarget::mi300x(), AmdTarget::mi350x()] {
        let p = compile_for_launch(k, target, launch, &params, &buffers)?;
        for input in [[1u32, 0, 3, 4], [0, 2, 0, 0]] {
            let mut arena = input
                .into_iter()
                .flat_map(u32::to_le_bytes)
                .collect::<Vec<_>>();
            arena.resize(32, 0x55);
            let mut cpu = arena.clone();
            run(k, launch, &params, &mut cpu, &[])?;
            p.simulate([1; 3], &params, &mut arena, &buffers)?;
            assert_eq!(arena, cpu);
        }
    }
    Ok(())
}

#[test]
fn guarded_early_exits_keep_lane_results_and_reject_unfinished_work() -> Test {
    let source = PROGRAM
        .replace(
            "  %14:i32 = redux add false %12 %13",
            r#"  %17:i32 = const 0x0
  %18:pred = cmp eq false false %12 %17
  cond %18 ^4 | ^1 %17 %12 %5 %9
block ^1 %19:i32 %20:i32 %21:i64 %22:i64
  %23:pred = cmp eq false false %19 %20
  cond %23 ^3 %19 %21 %22 | ^2 %19 %20 %21 %22
block ^2 %24:i32 %25:i32 %26:i64 %27:i64
  %28:i32 = const 0x1
  %29:i32 = alu add false false rne false false %24 %28
  %30:i32 = const 0x42
  %31:pred = cmp lt false false %29 %30
  cond %31 ^1 %29 %25 %26 %27 | ^3 %29 %26 %27
block ^3 %14:i32 %32:i64 %33:i64"#,
        )
        .replace("false %5 %9", "false %32 %33")
        .replace("  ret", "  br ^4\nblock ^4\n  ret");
    let module: Module = source.parse()?;
    let k = &module.kernels[0];
    let launch = Launch {
        block: [4, 1, 1],
        ..Launch::default()
    };
    let params = pack_params(k, &[0, 16])?;
    let buffers = [(0, 16), (16, 16)];
    for target in [AmdTarget::mi300x(), AmdTarget::mi350x()] {
        let p = compile_for_launch(k, target, launch, &params, &buffers)?;
        for count in [1u32, 63, 64, 80] {
            let mut arena = [0, 3, count, 2]
                .into_iter()
                .flat_map(u32::to_le_bytes)
                .collect::<Vec<_>>();
            arena.resize(32, 0x55);
            let mut expected = arena.clone();
            let result = p.simulate([1; 3], &params, &mut arena, &buffers);
            if count < 64 {
                result?;
                run(k, launch, &params, &mut expected, &[])?;
            } else {
                assert!(result.is_err());
            }
            assert_eq!(arena, expected);
        }
    }
    Ok(())
}

#[test]
fn single_lane_tagged_object_rejects_bad_addresses_without_writeback() -> Test {
    let source = r#"kir 1
kernel objects 32 0 0
data global objects_data 0 64 16 -
block ^0
  %0:i64 = const 0x0
  %1:ptr.global = address %0
  %2:i64 = load gpu relaxed %1
  %3:ptr.generic = address %2
  %4:i32 = const 0x3
  %5:i32 = atomic add false gpu relaxed %3 %4
  %6:i32 = load gpu relaxed %3
  %7:i64 = const 0x8
  %8:ptr.global = address %7
  = store gpu relaxed %8 %6
  ret
end
"#;
    let m: Module = source.parse()?;
    let k = &m.kernels[0];
    let launch = Launch {
        block: [1; 3],
        ..Launch::default()
    };
    for target in [AmdTarget::mi300x(), AmdTarget::mi350x()] {
        let p = compile_for_launch(k, target, launch, &[], &[])?;
        assert!(p.requires_lds_audit() && p.requires_exclusive_buffers());
        let shared = 1u64 << 61;
        for pointer in [16, shared + 28, 17, 64, shared + 32, 1u64 << 32, 1u64 << 63] {
            let mut image = kir::interp::static_memory(&m)?;
            image.global[..8].copy_from_slice(&pointer.to_le_bytes());
            image.global[16..20].copy_from_slice(&7u32.to_le_bytes());
            let mut expected = image.global.clone();
            let result = p.simulate_with_module(launch.grid, &[], &mut [], &[], &mut image);
            if pointer == 16 || pointer == shared + 28 {
                result?;
                run(k, launch, &[], &mut expected, &[])?;
                assert_eq!(image.global[8], if pointer == 16 { 10 } else { 3 });
            } else {
                assert!(result.is_err());
            }
            assert_eq!(image.global, expected);
        }
    }
    Ok(())
}

#[test]
fn elected_shared_add_requires_unambiguous_returns_and_waits() -> Test {
    let source = PROGRAM
        .replace("transform 0", "transform 128")
        .replace(
            "  %14:i32 = redux add false %12 %13",
            r#"  %17:ptr.shared = address %9
  %18:i32 = const 0xb
  = store cta relaxed %17 %18
  = warpbarrier %13
  %19:i32 = const 0x0
  %20:pred = cmp eq false false %12 %19
  cond %20 ^2 %5 %9 %19 | ^1 %5 %9 %12
block ^1 %21:i64 %22:i64 %23:i32
  %24:i32 = const 0x0
  %25:ptr.shared = address %24
  %26:i32 = atomic add false cta relaxed %25 %23
  br ^2 %21 %22 %26
block ^2 %27:i64 %28:i64 %14:i32"#,
        )
        .replace("false %5 %9", "false %27 %28");
    let m: Module = source.parse()?;
    let k = &m.kernels[0];
    let params = pack_params(k, &[0, 128])?;
    let buffers = [(0, 128), (128, 128)];
    let launch = Launch {
        block: [32, 1, 1],
        ..Launch::default()
    };
    for target in [AmdTarget::mi300x(), AmdTarget::mi350x()] {
        let p = compile_for_launch(k, target, launch, &params, &buffers)?;
        assert!(p.requires_lds_audit());
        let a = p.artifact();
        let info = a.hsaco_info();
        let mut code = amd_isa::decode_program(
            target.arch(),
            &a.hsaco_bytes()[info.code_file_offset..][..info.code_bytes],
        )?;
        let i = code
            .iter()
            .position(|v| matches!(v, amd_isa::AmdInst::DsAddReturn { .. }))
            .ok_or("missing returning atomic")?;
        code.remove(i + 1);
        assert!(amd_codegen::verify_hazards(target, &a.contract().abi, &code).is_err());
        for elected in [1, 2] {
            let mut arena = vec![0; 256];
            for index in 0..elected {
                arena[4 * (index + 7)] = 3;
            }
            let mut expected = arena.clone();
            let result = p.simulate(launch.grid, &params, &mut arena, &buffers);
            if elected == 1 {
                result?;
                run(k, launch, &params, &mut expected, &[])?;
                assert_eq!(arena[128 + 28], 11);
            } else {
                assert!(
                    result
                        .expect_err("two leaders")
                        .contains("ambiguous atomic")
                );
            }
            assert_eq!(arena, expected);
        }
    }
    Ok(())
}

#[test]
fn dynamic_partition_masks_must_agree_and_include_the_caller() -> Test {
    let source = PROGRAM
        .replace(
            "  %14:i32 = redux add false %12 %13",
            r#"  %17:i32 = const 0x0
  %18:pred = cmp eq false false %12 %17
  cond %18 ^2 %5 %9 %17 | ^1 %5 %9 %6 %12
block ^1 %19:i64 %20:i64 %21:i32 %22:i32
  %23:i32 = redux add true %21 %22
  br ^2 %19 %20 %23
block ^2 %24:i64 %25:i64 %14:i32"#,
        )
        .replace("false %5 %9", "false %24 %25");
    let m: Module = source.parse()?;
    let k = &m.kernels[0];
    let params = pack_params(k, &[0, 128])?;
    let buffers = [(0, 128), (128, 128)];
    let launch = Launch {
        block: [32, 1, 1],
        ..Launch::default()
    };
    for target in [AmdTarget::mi300x(), AmdTarget::mi350x()] {
        let p = compile_for_launch(k, target, launch, &params, &buffers)?;
        for first in [0x55555555u32, 1, 2, 0] {
            let mut arena = (0..32)
                .flat_map(|lane| {
                    match lane {
                        0 => first,
                        _ if lane % 2 == 0 => 0x55555555,
                        _ => 0xaaaaaaaa,
                    }
                    .to_le_bytes()
                })
                .collect::<Vec<_>>();
            arena.resize(256, 0xcd);
            let mut expected = arena.clone();
            let result = p.simulate(launch.grid, &params, &mut arena, &buffers);
            if first == 0x55555555 {
                result?;
                run(k, launch, &params, &mut expected, &[])?;
                assert_eq!(&arena[128..132], &240u32.to_le_bytes());
            } else {
                assert!(result.is_err());
            }
            assert_eq!(arena, expected);
        }
    }
    Ok(())
}

#[test]
fn guarded_copy_loop_checks_the_last_active_word_and_trip_bound() -> Test {
    let source = PROGRAM
        .replace(
            "  %14:i32 = redux add false %12 %13",
            r#"  %17:i32 = const 0x0
  %18:pred = cmp ne false false %12 %17
  cond %18 ^1 %6 | ^2
block ^1 %19:i32
  %20:i64 = cvt false false false rne false false %19
  %21:i64 = alu mul false false rne false false %20 %8"#,
        )
        .replace("%5 %9", "%5 %21")
        .replace(
            "  = store gpu relaxed %16 %14",
            r#"  = store gpu relaxed %16 %19
  %22:i32 = const 0x4
  %23:i32 = alu add false false rne false false %19 %22
  %24:pred = cmp lt false false %23 %12
  cond %24 ^1 %23 | ^2
block ^2"#,
        );
    let m: Module = source.parse()?;
    let k = &m.kernels[0];
    let launch = Launch {
        block: [4, 1, 1],
        ..Launch::default()
    };
    let params = pack_params(k, &[0, 16])?;
    for target in [AmdTarget::mi300x(), AmdTarget::mi350x()] {
        for (len, end, ok) in [(11, 11u32, true), (11, 12, false), (132, 132, false)] {
            let buffers = [(0, 16), (16, 4 * len)];
            let p = compile_for_launch(k, target, launch, &params, &buffers)?;
            let mut arena = [end, end, 0, end]
                .into_iter()
                .flat_map(u32::to_le_bytes)
                .collect::<Vec<_>>();
            arena.resize(16 + 4 * len, 0x55);
            let mut expected = arena.clone();
            if ok {
                run(k, launch, &params, &mut expected, &[])?;
            }
            assert_eq!(
                p.simulate(launch.grid, &params, &mut arena, &buffers)
                    .is_ok(),
                ok
            );
            assert_eq!(arena, expected);
        }
    }
    Ok(())
}

#[test]
fn single_warp_snapshot_requires_agreement_between_store_instructions() -> Test {
    for value in ["%12", "%13"] {
        let source = PROGRAM
            .replace(
                "  %14:i32 = redux add false %12 %13",
                r#"  %17:i64 = cvt false false false rne false false %12
  %18:i64 = alu mul false false rne false false %17 %8"#,
            )
            .replace("%5 %9", "%2 %18")
            .replace(
                "  = store gpu relaxed %16 %14",
                &format!(
                    r#"  %19:pred = cmp ne false false %12 %13
  cond %19 ^1 | ^2
block ^1
  = store gpu relaxed %11 %12
  = store gpu relaxed %16 {value}
  br ^2
block ^2"#
                ),
            );
        let m: Module = source.parse()?;
        let k = &m.kernels[0];
        let launch = Launch {
            block: [4, 1, 1],
            ..Launch::default()
        };
        let params = pack_params(k, &[0, 16])?;
        let buffers = [(0, 16), (16, 16)];
        for target in [AmdTarget::mi300x(), AmdTarget::mi350x()] {
            let p = compile_for_launch(k, target, launch, &params, &buffers)?;
            assert!(p.requires_scatter_audit());
            for indices in [[0u32, 1, 2, 3], [0, 0, 2, 3]] {
                let mut arena = indices
                    .into_iter()
                    .flat_map(u32::to_le_bytes)
                    .collect::<Vec<_>>();
                arena.resize(32, 0xda);
                let before = arena.clone();
                let result = p.simulate(launch.grid, &params, &mut arena, &buffers);
                assert_eq!(result.is_ok(), value == "%12" && indices[1] == 1);
                assert_eq!(arena, before);
            }
        }
    }
    Ok(())
}

#[test]
fn guarded_cta_loop_checks_entry_and_convergence_before_publication() -> Test {
    let source = PROGRAM
        .replace(
            "  %14:i32 = redux add false %12 %13",
            r#"  %17:i32 = const 0x0
  %18:pred = cmp eq false false %12 %17
  cond %18 ^3 | ^1
block ^1
  = barrier sync false false %17
  br ^2
block ^2"#,
        )
        .replace(
            "  = store gpu relaxed %16 %14",
            r#"  = store gpu relaxed %16 %12
  %19:i32 = const 0x1
  %20:pred = cmp gt false false %12 %19
  cond %20 ^1 | ^3
block ^3"#,
        );
    let m: Module = source.parse()?;
    let k = &m.kernels[0];
    let launch = Launch {
        block: [4, 1, 1],
        ..Launch::default()
    };
    let params = pack_params(k, &[0, 16])?;
    let buffers = [(0, 16), (16, 16)];
    for target in [AmdTarget::mi300x(), AmdTarget::mi350x()] {
        let p = compile_for_launch(k, target, launch, &params, &buffers)?;
        for input in [1u32, 0, 2] {
            let mut arena = [input; 4]
                .into_iter()
                .flat_map(u32::to_le_bytes)
                .collect::<Vec<_>>();
            arena.resize(32, 0xda);
            let mut expected = arena.clone();
            if input == 1 {
                run(k, launch, &params, &mut expected, &[])?;
            }
            assert_eq!(
                p.simulate(launch.grid, &params, &mut arena, &buffers)
                    .is_ok(),
                input == 1
            );
            assert_eq!(arena, expected);
        }
    }
    Ok(())
}

#[test]
fn branch_profile_recomputes_payloads_and_rejects_an_untrained_edge() -> Test {
    let source = PROGRAM
        .replace(
            "  %14:i32 = redux add false %12 %13",
            r#"  %17:i32 = const 0x0
  %18:pred = cmp ne false false %12 %17
  cond %18 ^1 | ^2
block ^1"#,
        )
        .replace(
            "  = store gpu relaxed %16 %14",
            r#"  = store gpu relaxed %16 %12
  br ^2
block ^2"#,
        );
    let m: Module = source.parse()?;
    let k = &m.kernels[0];
    let launch = Launch {
        block: [4, 1, 1],
        ..Launch::default()
    };
    let params = pack_params(k, &[0, 16])?;
    let buffers = [(0, 16), (16, 16)];
    let image = |words: [u32; 4]| {
        let mut bytes = words
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect::<Vec<_>>();
        bytes.resize(32, 0xda);
        bytes
    };
    let train = image([1, 0, 3, 4]);
    let profile = kir::interp::profile_branches(k, launch, &params, &train, &[])?;
    assert_eq!(train, image([1, 0, 3, 4]));
    for target in [AmdTarget::mi300x(), AmdTarget::mi350x()] {
        let p = amd_codegen::general::compile_profiled(
            k,
            target,
            launch,
            &params,
            &buffers,
            &[0, 8],
            profile.clone(),
        )?;
        assert_eq!(p.fault_bytes(), 16);
        for (input, ok) in [
            ([91, 0, 7, 5], true),
            ([8, 2, 7, 5], false),
            ([1, 0, 0, 4], false),
        ] {
            let mut arena = image(input);
            let mut expected = arena.clone();
            if ok {
                run(k, launch, &params, &mut expected, &[])?;
            }
            assert_eq!(
                p.simulate(launch.grid, &params, &mut arena, &buffers)
                    .is_ok(),
                ok
            );
            assert_eq!(arena, expected);
        }
    }
    Ok(())
}

#[test]
fn scalar_arena_addresses_only_resolve_inside_bound_allocations() -> Test {
    let m: Module = PROGRAM.parse()?;
    let k = &m.kernels[0];
    let launch = Launch {
        block: [32, 1, 1],
        ..Launch::default()
    };
    let params = pack_params(k, &[0, 128])?;
    let buffers = [(0, 256)];
    let mut initial = (0..64u32).flat_map(u32::to_le_bytes).collect::<Vec<_>>();
    let mut cpu = initial.clone();
    run(k, launch, &params, &mut cpu, &[])?;
    for target in [AmdTarget::mi300x(), AmdTarget::mi350x()] {
        let compile = |p: &[u8], regions: &[(usize, usize)]| {
            amd_codegen::general::compile_with_relocations(k, target, launch, p, regions, &[0])
        };
        let p = compile(&params, &buffers)?;
        assert_eq!(p.artifact().contract().abi.args.len(), 1);
        let mut got = initial.clone();
        p.simulate(launch.grid, &params, &mut got, &buffers)?;
        assert_eq!(got, cpu);
        let out = pack_params(k, &[0, 256])?;
        assert!(compile(&out, &buffers).is_err());
        assert!(compile(&params, &[(0, 128), (128, 128)]).is_err());
        let before = initial.clone();
        assert!(
            p.simulate(launch.grid, &out, &mut initial, &buffers)
                .is_err()
        );
        assert_eq!(initial, before);
    }
    Ok(())
}
