// SPDX-License-Identifier: MIT OR Apache-2.0
use amd_codegen::general::compile_reusable;
use amd_isa::AmdTarget;
use kir::interp::{Launch, pack_params, run};
use kir::ir::Module;
type Test = Result<(), Box<dyn std::error::Error>>;

#[test]
fn one_binary_runs_changed_grids_parameters_and_layouts() -> Test {
    let module: Module = include_str!("../../../examples/kir/saxpy.kir").parse()?;
    let k = &module.kernels[0];
    for target in [AmdTarget::mi300x(), AmdTarget::mi350x()] {
        let p = compile_reusable(k, target, [32, 1, 1])?;
        let binary = p.artifact().hsaco_bytes().to_vec();
        for (groups, n, alpha, gap) in [(1, 17, 1.5f32, 4), (2, 64, -2.0, 12), (7, 197, 3.0, 128)] {
            let launch = Launch {
                grid: [groups, 1, 1],
                block: p.logical_block(),
                ..Launch::default()
            };
            let mut arena = vec![0xab; gap];
            let mut expected = arena.clone();
            for j in 0..n {
                let x = (j % 11) as f32;
                arena.extend(x.to_le_bytes());
                expected.extend(x.to_le_bytes());
            }
            let y = arena.len();
            for j in 0..n {
                arena.extend(1f32.to_le_bytes());
                expected.extend(((j % 11) as f32 * alpha + 1.0).to_le_bytes());
            }
            let params = pack_params(k, &[n as u64, alpha.to_bits().into(), gap as u64, y as u64])?;
            let mut cpu = arena.clone();
            run(k, launch, &params, &mut cpu, &[])?;
            assert_eq!(cpu, expected);
            p.simulate(
                launch,
                &params,
                &mut arena,
                &[],
                &[(gap, n * 4), (y, n * 4)],
            )?;
            assert_eq!(arena, expected);
            assert_eq!(binary, p.artifact().hsaco_bytes());
        }
    }
    Ok(())
}

#[test]
fn reusable_faults_and_unbound_gaps_never_publish_partial_results() -> Test {
    let module: Module = include_str!("../../../examples/kir/saxpy.kir").parse()?;
    let k = &module.kernels[0];
    let launch = Launch {
        block: [8, 1, 1],
        ..Launch::default()
    };
    let p = compile_reusable(k, AmdTarget::mi350x(), launch.block)?;
    for x in [32, 1, 1u64 << 32, u64::MAX - 3, 68] {
        let mut arena = vec![0x3f; 96];
        let before = arena.clone();
        let params = pack_params(k, &[8, 1f32.to_bits().into(), x, 64])?;
        assert!(
            p.simulate(launch, &params, &mut arena, &[], &[(0, 32), (64, 32)])
                .is_err()
        );
        assert_eq!(arena, before);
    }
    Ok(())
}

#[test]
fn reusable_atomic_returns_old_word_and_preserves_cas_operand_order() -> Test {
    let source = "kir 1
kernel update 0 0 16
param ptr i64 0 8
param expected i32 8 4
param replacement i32 12 4
block ^0
  %0:i64 = const 0x0
  %1:ptr.param = address %0
  %2:i64 = load gpu relaxed %1
  %3:i64 = const 0x8
  %4:ptr.param = address %3
  %5:i32 = load gpu relaxed %4
  %6:i64 = const 0xc
  %7:ptr.param = address %6
  %8:i32 = load gpu relaxed %7
  %9:ptr.global = address %2
  %10:i32 = atomic cas false gpu relaxed %9 %5 %8
  %11:i64 = const 0x4
  %12:i64 = alu add false false rne false false %2 %11
  %13:ptr.global = address %12
  = store gpu relaxed %13 %10
  ret
end";
    let module: Module = source.parse()?;
    let k = &module.kernels[0];
    for target in [AmdTarget::mi300x(), AmdTarget::mi350x()] {
        let p = compile_reusable(k, target, [1; 3])?;
        for (start, exp, val) in [(7u32, 7u32, 42u32), (63, 4, 0), (0, 0, u32::MAX)] {
            let params = pack_params(k, &[0, exp.into(), val.into()])?;
            let mut arena = [start.to_le_bytes(), [0; 4]].concat();
            let launch = Launch {
                block: [1; 3],
                ..Launch::default()
            };
            p.simulate(launch, &params, &mut arena, &[], &[(0, 8)])?;
            assert_eq!(
                arena,
                [
                    if exp == start { val } else { start }.to_le_bytes(),
                    start.to_le_bytes()
                ]
                .concat()
            );
        }
    }
    Ok(())
}

#[test]
fn virtual_clock_uses_runtime_bounds_and_rejects_exhaustion() -> Test {
    let source = "kir 1
kernel delay 0 0 8
param length i64 0 8
block ^0
  %0:i64 = const 0x0
  %1:ptr.param = address %0
  %2:i64 = load gpu relaxed %1
  %3:i64 = special clock64
  %4:i64 = alu add true false rne false false %3 %2
  br ^1 %4
block ^1 %6:i64
  %5:i64 = special clock64
  %7:pred = cmp lt true false %5 %6
  cond %7 ^1 %6 | ^2
block ^2
  ret
end";
    let module: Module = source.parse()?;
    let k = &module.kernels[0];
    let launch = Launch {
        block: [32, 1, 1],
        ..Launch::default()
    };
    for target in [AmdTarget::mi300x(), AmdTarget::mi350x()] {
        let (p, plan) =
            amd_codegen::compose::Candidates::compile_reusable_comparison(k, target, launch.block)?;
        let candidate = plan.checked_program();
        assert!(p.uses_virtual_clock());
        assert_eq!(
            candidate.is_some(),
            target == AmdTarget::mi350x() && !cfg!(feature = "scalarize")
        );
        if candidate.is_some() {
            assert_eq!(plan.id(0), "clock_operands");
            let args = pack_params(k, &[80])?;
            let input = amd_codegen::compose::Inputs {
                launch,
                params: &args,
                arena: &[],
                ranges: &[],
            };
            assert_eq!(plan.eligible(&input), Err("external_bindings"));
        }
        for program in std::iter::once(&p).chain(candidate) {
            for (limit, expected) in [(0, 10), (3, 10), (4, 13), (80, 88)] {
                let args = pack_params(k, &[limit])?;
                let (_, ticks) = program.simulate_with_ticks(launch, &args, &mut [], &[], &[])?;
                assert_eq!(ticks, Some(expected));
            }
            let args = pack_params(k, &[1000])?;
            assert!(program.simulate(launch, &args, &mut [], &[], &[]).is_err());
        }
    }
    Ok(())
}

#[test]
fn reusable_native_loop_preserves_parallel_copies_and_rejects_exhaustion() -> Test {
    let source = "kir 1
kernel fibonacci 0 0 12
param out i64 0 8
param length i32 8 4
block ^0
  %0:i64 = const 0x0
  %1:ptr.param = address %0
  %26:i64 = load gpu relaxed %1
  %2:ptr.global = address %26
  %3:i64 = const 0x8
  %4:ptr.param = address %3
  %5:i32 = load gpu relaxed %4
  %6:i32 = const 0x0
  %7:i32 = const 0x1
  br ^1 %6 %7 %6
block ^1 %8:i32 %9:i32 %10:i32
  %11:i32 = alu add false false rne false false %8 %9
  %12:i32 = alu add false false rne false false %10 %7
  %13:pred = cmp lt false false %12 %5
  cond %13 ^1 %9 %11 %12 | ^2 %9
block ^2 %14:i32
  = store gpu relaxed %2 %14
  ret
end";
    // Cross the threshold for retaining a native loop.
    let additions = (15..25)
        .map(|id| format!("  %{id}:i32 = alu add false false rne false false %8 %7\n"))
        .collect::<String>();
    let module: Module = source
        .replace("  %11:i32", &format!("{additions}  %11:i32"))
        .parse()?;
    let k = &module.kernels[0];
    let launch = Launch {
        block: [1, 1, 1],
        ..Launch::default()
    };
    for target in [AmdTarget::mi300x(), AmdTarget::mi350x()] {
        let p = compile_reusable(k, target, launch.block)?;
        let a = p.artifact();
        let info = a.hsaco_info();
        let mut code = amd_isa::decode_program(
            target.arch(),
            &a.hsaco_bytes()[info.code_file_offset..info.code_file_offset + info.code_bytes],
        )
        .map_err(|e| e.to_string())?;
        let branch = code
            .iter_mut()
            .find(|i| matches!(i, amd_isa::AmdInst::SBranchScc1(_)))
            .ok_or("missing native loop")?;
        *branch = amd_isa::AmdInst::SBranchScc1(-1);
        assert!(amd_codegen::verify_hazards(target, &a.contract().abi, &code).is_err());
        for (limit, expected) in [(1, 1u32), (4, 3), (12, 144), (32, 2178309), (33, 0)] {
            let args = pack_params(k, &[0, limit])?;
            let mut out = [0u8; 4];
            let result = p.simulate(launch, &args, &mut out, &[], &[(0, 4)]);
            if limit > 32 {
                assert!(result.is_err());
            } else {
                result?;
            }
            assert_eq!(u32::from_le_bytes(out), expected);
        }
    }
    Ok(())
}

#[test]
fn wide_atomics_return_both_words_and_wrap() -> Test {
    for (ty, init, inc, sum) in [
        ("i64", u64::MAX - 3, 0x1_0000_0004, 0x1_0000_0000),
        (
            "f64",
            (-1.25f64).to_bits(),
            4f64.to_bits(),
            2.75f64.to_bits(),
        ),
    ] {
        let source = format!(
            "kir 1
kernel wide 0 0 16
param ptr i64 0 8
param delta {ty} 8 8
block ^0
  %0:i64 = const 0x0
  %1:ptr.param = address %0
  %2:i64 = load gpu relaxed %1
  %3:i64 = const 0x8
  %4:ptr.param = address %3
  %5:{ty} = load gpu relaxed %4
  %6:ptr.global = address %2
  %7:{ty} = atomic add false gpu relaxed %6 %5
  %8:i64 = alu add false false rne false false %2 %3
  %9:ptr.global = address %8
  = store gpu relaxed %9 %7
  ret
end"
        );
        let module: Module = source.parse()?;
        let k = &module.kernels[0];
        let launch = Launch {
            block: [1, 1, 1],
            ..Launch::default()
        };
        let args = pack_params(k, &[0, inc])?;
        for target in [AmdTarget::mi300x(), AmdTarget::mi350x()] {
            let p = compile_reusable(k, target, launch.block)?;
            let mut out = [init.to_le_bytes(), [0; 8]].concat();
            p.simulate(launch, &args, &mut out, &[], &[(0, 16)])?;
            assert_eq!(out, [sum.to_le_bytes(), init.to_le_bytes()].concat());
        }
    }
    Ok(())
}

#[test]
fn directed_double_matches_kir_for_overflow_underflow_and_inexact_results() -> Test {
    for op in ["add", "mul", "div"] {
        let source = format!(
            "kir 1
kernel directed 0 0 24
param x f64 0 8
param y f64 8 8
param out i64 16 8
block ^0
  %0:i64 = const 0x0
  %1:ptr.param = address %0
  %2:f64 = load gpu relaxed %1
  %3:i64 = const 0x8
  %4:ptr.param = address %3
  %5:f64 = load gpu relaxed %4
  %6:i64 = const 0x10
  %7:ptr.param = address %6
  %8:i64 = load gpu relaxed %7
  %9:ptr.global = address %8
  %10:i64 = alu add false false rne false false %8 %3
  %11:ptr.global = address %10
  %12:f64 = alu {op} false false rm false false %2 %5
  %13:f64 = alu {op} false false rp false false %2 %5
  = store gpu relaxed %9 %12
  = store gpu relaxed %11 %13
  ret
end"
        );
        let m: Module = source.parse()?;
        let k = &m.kernels[0];
        let launch = Launch {
            block: [1; 3],
            ..Launch::default()
        };
        for target in [AmdTarget::mi300x(), AmdTarget::mi350x()] {
            let p = compile_reusable(k, target, launch.block)?;
            if op != "div" {
                let a = p.artifact();
                let info = a.hsaco_info();
                let mut code = amd_isa::decode_program(
                    target.arch(),
                    &a.hsaco_bytes()[info.code_file_offset..][..info.code_bytes],
                )
                .map_err(|e| e.to_string())?;
                let restore = code
                    .iter_mut()
                    .find(|i| matches!(i, amd_isa::AmdInst::SetRound64(0)))
                    .ok_or("missing MODE restore")?;
                *restore = amd_isa::AmdInst::SNop { count: 1 };
                assert!(amd_codegen::verify_hazards(target, &a.contract().abi, &code).is_err());
            }
            for (x, y) in [
                (1.0, 3.0),
                (1.0, 2f64.powi(-55)),
                (1.0, -1.0),
                (-0.0, 0.5),
                (1.1, 1.3),
                (-1.1, 1.3),
                (f64::MAX, 0.25),
                (-f64::MAX, 2.0),
                (f64::MAX, f64::MAX),
                (f64::from_bits(1), 0.125),
                (-f64::from_bits(1), 3.0),
                (f64::MIN_POSITIVE, f64::MAX),
            ] {
                let args = pack_params(k, &[x.to_bits(), y.to_bits(), 0])?;
                let mut got = [0; 16];
                let mut expected = got;
                run(k, launch, &args, &mut expected, &[])?;
                p.simulate(launch, &args, &mut got, &[], &[(0, 16)])?;
                assert_eq!(got, expected, "{x} {op} {y}");
            }
        }
    }
    Ok(())
}

#[test]
fn scalar_graph_rejects_misaligned_forward_skip() -> Test {
    let mut source = String::from(
        "kir 1
kernel scalar_graph 0 8 8
param out i64 0 8
",
    );
    for i in 0..129 {
        source.push_str(&format!("block ^{i}\n  br ^{}\n", i + 1));
    }
    source.push_str(
        "block ^129
  %0:i64 = const 0x0
  %1:ptr.param = address %0
  %2:i64 = load gpu relaxed %1
  %3:ptr.global = address %2
  %4:i32 = const 0x1
  = store gpu relaxed %3 %4
  ret
end",
    );
    let m: Module = source.parse()?;
    let target = AmdTarget::mi350x();
    let p = compile_reusable(&m.kernels[0], target, [1; 3])?;
    let a = p.artifact();
    let info = a.hsaco_info();
    let mut code = amd_isa::decode_program(
        target.arch(),
        &a.hsaco_bytes()[info.code_file_offset..][..info.code_bytes],
    )
    .map_err(|e| e.to_string())?;
    let branch = code
        .iter_mut()
        .find(|i| matches!(i,amd_isa::AmdInst::SBranchScc1(d) if *d>0))
        .ok_or("missing forward skip")?;
    *branch = amd_isa::AmdInst::SBranchScc1(1);
    assert!(amd_codegen::verify_hazards(target, &a.contract().abi, &code).is_err());
    Ok(())
}

#[test]
fn reusable_sqrt_f64_rounds_the_full_significand() -> Test {
    let source = "kir 1
kernel root 0 0 16
param x f64 0 8
param out i64 8 8
block ^0
  %0:i64 = const 0x0
  %1:ptr.param = address %0
  %2:f64 = load gpu relaxed %1
  %3:i64 = const 0x8
  %4:ptr.param = address %3
  %5:i64 = load gpu relaxed %4
  %6:ptr.global = address %5
  %7:f64 = alu sqrt false false rne false false %2
  = store gpu relaxed %6 %7
  ret
end";
    let module: Module = source.parse()?;
    let k = &module.kernels[0];
    let launch = Launch {
        block: [1; 3],
        ..Launch::default()
    };
    for target in [AmdTarget::mi300x(), AmdTarget::mi350x()] {
        let p = compile_reusable(k, target, launch.block)?;
        let a = p.artifact();
        let info = a.hsaco_info();
        let code = amd_isa::decode_program(
            target.arch(),
            &a.hsaco_bytes()[info.code_file_offset..][..info.code_bytes],
        )
        .map_err(|e| e.to_string())?;
        // The simulator models an exact sqrt. Using a hardware estimate
        // alone would pass this differential test but fail on MI350X.
        assert!(!code.iter().any(|i| matches!(
            i,
            amd_isa::AmdInst::VUnary {
                op: amd_isa::UnaryOp::SqrtF64,
                ..
            }
        )));
        for x in [
            64.0,
            0.0,
            -0.0,
            2.0,
            3.0,
            1.0_f64.next_down(),
            1.0_f64.next_up(),
            f64::from_bits(1),
            f64::MIN_POSITIVE.next_down(),
            f64::MIN_POSITIVE,
            f64::MAX,
            f64::INFINITY,
            f64::NEG_INFINITY,
            -2.0,
            f64::NAN,
        ] {
            let args = pack_params(k, &[x.to_bits(), 0])?;
            let mut out = [0; 8];
            p.simulate(launch, &args, &mut out, &[], &[(0, 8)])?;
            let expected = if x < 0.0 || x.is_nan() {
                f64::NAN
            } else {
                x.sqrt()
            };
            assert_eq!(u64::from_le_bytes(out), expected.to_bits(), "{x:?}");
        }
    }
    Ok(())
}

#[test]
fn reusable_envreg_ignores_padding_and_gfx950_separates_special_functions() -> Test {
    use amd_isa::{AmdInst as I, Sgpr, UnaryOp, VecSrc};
    let source = "kir 1
kernel special 0 0 12
param out i64 0 8
param arg f32 8 4
block ^0
  %0:i64 = const 0x0
  %1:ptr.param = address %0
  %2:i64 = load gpu relaxed %1
  %3:ptr.global = address %2
  %4:i32 = envreg 1
  = store gpu relaxed %3 %4
  %5:i64 = const 0x8
  %6:ptr.param = address %5
  %7:f32 = load gpu relaxed %6
  %8:f32 = alu rsqrt false false rne false false %7
  %9:i64 = const 0x4
  %10:i64 = alu add false false rne false false %2 %9
  %11:ptr.global = address %10
  = store gpu relaxed %11 %8
  ret
end";
    let module: Module = source.parse()?;
    let k = &module.kernels[0];
    for target in [AmdTarget::mi300x(), AmdTarget::mi350x()] {
        let p = compile_reusable(k, target, [1; 3])?;
        let a = p.artifact();
        let info = a.hsaco_info();
        let code = amd_isa::decode_program(
            target.arch(),
            &a.hsaco_bytes()[info.code_file_offset..][..info.code_bytes],
        )
        .map_err(|e| e.to_string())?;
        assert!(!code.iter().any(|i| matches!(
            i,
            I::VMovB32 {
                src: VecSrc::Scalar(amd_isa::ScalarSrc::Sgpr(Sgpr(19))),
                ..
            }
        )));
        let pos = code
            .iter()
            .position(|i| {
                matches!(
                    i,
                    I::VUnary {
                        op: UnaryOp::Rsqrt,
                        ..
                    }
                )
            })
            .ok_or("missing reciprocal square root")?;
        assert_eq!(
            matches!(code[pos + 1], I::SNop { count: 0 }),
            target == AmdTarget::mi350x()
        );
    }
    Ok(())
}

#[test]
fn repeated_reads_respect_volatile_and_intervening_stores() -> Test {
    use amd_isa::{AmdInst, SgprPair, decode_program};
    let source = "kir 1
kernel twice 0 0 8
param ptr i64 0 8
block ^0
  %0:i64 = const 0x0
  %1:ptr.param = address %0
  %2:i64 = load gpu relaxed %1
  %3:ptr.global = address %2
  %9:i64 = load gpu relaxed %1
  %10:ptr.global = address %9
  %4:i32 = load gpu relaxed %3
  %5:i32 = load gpu relaxed %10
  %6:i32 = alu add false false rne false false %4 %5
  = store gpu relaxed %3 %6
  %7:i32 = load gpu relaxed %3
  %8:i32 = alu add false false rne false false %7 %4
  = store gpu relaxed %3 %8
  ret
end";
    for (order, parameter_loads) in [("relaxed", 1), ("volatile", 2)] {
        let module: Module = source
            .replace("i32 = load gpu relaxed", &format!("i32 = load gpu {order}"))
            .parse()?;
        let k = &module.kernels[0];
        let launch = Launch {
            block: [1; 3],
            ..Launch::default()
        };
        let params = pack_params(k, &[0])?;
        for target in [AmdTarget::mi300x(), AmdTarget::mi350x()] {
            let program = compile_reusable(k, target, launch.block)?;
            let artifact = program.artifact();
            let info = artifact.hsaco_info();
            let off = info.code_file_offset;
            let code = decode_program(
                target.arch(),
                &artifact.hsaco_bytes()[off..off + info.code_bytes],
            )?;
            // Both pointer reads precede any fault or change in active lanes.
            assert_eq!(
                code.iter()
                    .filter(|i| matches!(
                        i,
                        AmdInst::GlobalLoadU32x2 {
                            saddr: SgprPair(6),
                            ..
                        }
                    ))
                    .count(),
                parameter_loads
            );
            // Each arena read updates the fault mask. Even when the address
            // matches, keep both predicates and the read after the store.
            assert_eq!(
                code.iter()
                    .filter(|i| matches!(
                        i,
                        AmdInst::GlobalLoadU32 {
                            saddr: SgprPair(4),
                            ..
                        }
                    ))
                    .count(),
                3
            );
            for input in [7u32, u32::MAX] {
                let mut arena = input.to_le_bytes();
                let mut expected = arena;
                run(k, launch, &params, &mut expected, &[])?;
                program.simulate(launch, &params, &mut arena, &[], &[(0, 4)])?;
                assert_eq!(arena, expected);
                assert_eq!(u32::from_le_bytes(arena), input.wrapping_mul(3));
            }
        }
    }
    Ok(())
}

#[test]
fn integer_fusion_matches_kir_for_overflow_and_shift_boundaries() -> Test {
    use amd_isa::{AmdInst, TernaryOp as T, decode_program};
    for (inner, outer, expected) in [
        ("and", "or", T::AndOr),
        ("or", "or", T::Or3),
        ("add", "add", T::Add3),
        ("shl", "add", T::ShlAdd),
        ("add", "shl", T::AddShl),
        ("shl", "or", T::ShlOr),
    ] {
        let source = format!(
            "kir 1
kernel fused 0 0 20
param out i64 0 8
param a i32 8 4
param b i32 12 4
param c i32 16 4
block ^0
  %0:i64 = const 0x0
  %1:ptr.param = address %0
  %2:i64 = load gpu relaxed %1
  %3:ptr.global = address %2
  %4:i64 = const 0x8
  %5:ptr.param = address %4
  %6:i32 = load gpu relaxed %5
  %7:i64 = const 0xc
  %8:ptr.param = address %7
  %9:i32 = load gpu relaxed %8
  %10:i64 = const 0x10
  %11:ptr.param = address %10
  %12:i32 = load gpu relaxed %11
  %13:i32 = alu {inner} false false rne false false %6 %9
  %14:i32 = alu {outer} false false rne false false %13 %12
  = store gpu relaxed %3 %14
  ret
end"
        );
        // Multiplication by a power of two generates a raw shift. A KIR
        // shift additionally requires a saturation select after it.
        let source = if inner == "shl" {
            source
                .replace("%9:i32 = load gpu relaxed %8", "%9:i32 = const 0x80000000")
                .replace("alu shl ", "alu mul ")
        } else {
            source
        };
        let module: Module = source.parse()?;
        let k = &module.kernels[0];
        let launch = Launch {
            block: [1; 3],
            ..Launch::default()
        };
        for target in [AmdTarget::mi300x(), AmdTarget::mi350x()] {
            let program = compile_reusable(k, target, launch.block)?;
            let artifact = program.artifact();
            let info = artifact.hsaco_info();
            let off = info.code_file_offset;
            let code = decode_program(
                target.arch(),
                &artifact.hsaco_bytes()[off..off + info.code_bytes],
            )?;
            assert!(
                code.iter()
                    .any(|inst| matches!(inst, AmdInst::VTernary{op,..} if *op == expected)),
                "{expected:?}"
            );
            for values in [
                [0, 0xffff_ffff, 1, 31],
                [0, 0x8100_0001, 31, 2],
                [0, 0x1234_5678, 0, 0],
                [0, 0xffff_ffff, 3, 32],
                [0, 0xff00_ff00, 0xf0f0_f0f0, 65],
            ] {
                let params = pack_params(k, &values)?;
                let mut reference = [0; 4];
                let mut output = [0; 4];
                run(k, launch, &params, &mut reference, &[])?;
                program.simulate(launch, &params, &mut output, &[], &[(0, 4)])?;
                assert_eq!(output, reference, "{expected:?} {values:?}");
            }
        }
    }
    Ok(())
}
