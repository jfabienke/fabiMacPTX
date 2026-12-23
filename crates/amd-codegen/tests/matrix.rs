// SPDX-License-Identifier: MIT OR Apache-2.0
use amd_codegen::{
    MatrixSchedule as S, PanelTransfer as P, compile_matrix, simulate_matrix, verify_hazards,
};
use amd_isa::{AmdInst, AmdTarget, decode_program};
use kir::builder::{MatrixInput as T, MatrixPlan};

fn check(n: usize, input: T, block: u32, schedule: S) {
    let pack = if matches!(schedule, S::WaveK32 { .. } | S::PanelK32 { .. }) {
        8
    } else if matches!(input, T::F16 | T::Bf16) {
        4
    } else {
        1
    };
    let value =
        |m: usize, k: usize, i: usize| ((i * 13 + k * 17 + i * k * 5 + m * (7 + i)) % 3) as i32 - 1;
    let mut x = Vec::new();
    for m in 0..2 {
        for g in 0..n / pack {
            for i in 0..n {
                for j in 0..pack {
                    let v = value(m, g * pack + j, i);
                    match input {
                        T::F64 => x.extend_from_slice(&f64::from(v).to_le_bytes()),
                        T::F32 => x.extend_from_slice(&(v as f32).to_le_bytes()),
                        T::F16 => x.extend_from_slice(
                            &(match v {
                                -1 => 0xbc00u16,
                                0 => 0,
                                _ => 0x3c00,
                            })
                            .to_le_bytes(),
                        ),
                        T::Bf16 => {
                            x.extend_from_slice(&((v as f32).to_bits() >> 16).to_le_bytes()[..2])
                        }
                    }
                }
            }
        }
    }
    let mut expected = Vec::new();
    for i in 0..n {
        for j in 0..n {
            let v = (0..n).map(|k| value(0, k, i) * value(1, k, j)).sum::<i32>();
            if input == T::F64 {
                expected.extend_from_slice(&f64::from(v).to_le_bytes());
            } else {
                expected.extend_from_slice(&(v as f32).to_le_bytes());
            }
        }
    }
    let plan = MatrixPlan { n: n as u32, input };
    let p = compile_matrix(plan, AmdTarget::mi350x(), block, schedule).expect("compile");
    assert!(p.grid(x.len() - 1, expected.len()).is_err());
    let (got, _) = simulate_matrix(&p, &x).expect("execute");
    assert_eq!(got.len(), expected.len());
    assert_eq!(
        got.iter().zip(&expected).position(|(a, b)| a != b),
        None,
        "first mismatched byte {input:?} {schedule:?}"
    );
}

#[test]
fn k32_direct_rejects_bad_base_overlap_waits_and_restore() {
    use amd_isa::{AmdInst as I, Sgpr};
    let t = AmdTarget::mi350x();
    let plan = MatrixPlan {
        n: 128,
        input: T::F16,
    };
    let schedule = S::PanelK32 {
        tiles: 2,
        transfer: P::Direct,
    };
    for (target, block) in [(t, 128), (AmdTarget::mi300x(), 256)] {
        assert!(compile_matrix(plan, target, block, schedule).is_err());
    }
    let p = compile_matrix(plan, t, 256, schedule).expect("direct");
    let a = p.artifact();
    let info = a.hsaco_info();
    let code = decode_program(
        t.arch(),
        &a.hsaco_bytes()[info.code_file_offset..info.code_file_offset + info.code_bytes],
    )
    .expect("decode");
    let head = code
        .iter()
        .position(|i| matches!(i, I::SetM0(Some(_))))
        .expect("base");
    let restore = code
        .iter()
        .position(|i| matches!(i, I::SetM0(None)))
        .expect("restore");
    for (ip, replacement) in [
        (
            2,
            I::VMovB32 {
                dst: amd_isa::Vgpr(0),
                src: amd_isa::VecSrc::from_u32(0),
            },
        ),
        (head - 2, code[head - 3]),
        (head, I::SetM0(None)),
        (head + 1, I::SBarrier),
        (head + 3, I::SetM0(Some(Sgpr(10)))),
        (restore - 1, I::SNop { count: 0 }),
        (restore, I::SNop { count: 0 }),
        (restore + 3, I::SNop { count: 0 }),
        (restore + 12, I::SNop { count: 0 }),
    ] {
        let mut bad = code.clone();
        bad[ip] = replacement;
        assert!(
            verify_hazards(t, &a.contract().abi, &bad).is_err(),
            "accepted {ip}"
        );
    }
}

#[test]
fn k32_row_major_requires_matching_reads_strides_and_waits() {
    use amd_isa::AmdInst as I;
    let t = AmdTarget::mi350x();
    let plan = MatrixPlan {
        n: 128,
        input: T::F16,
    };
    let schedule = S::PanelK32 {
        tiles: 2,
        transfer: P::RowMajor,
    };
    for (target, block) in [(t, 128), (AmdTarget::mi300x(), 256)] {
        assert!(compile_matrix(plan, target, block, schedule).is_err());
    }
    for bad in [
        MatrixPlan { n: 32, ..plan },
        MatrixPlan {
            input: T::F32,
            ..plan
        },
        MatrixPlan {
            input: T::F64,
            ..plan
        },
    ] {
        assert!(compile_matrix(bad, t, 256, schedule).is_err());
    }
    let p = compile_matrix(plan, t, 256, schedule).expect("row major");
    let a = p.artifact();
    let info = a.hsaco_info();
    let code = decode_program(
        t.arch(),
        &a.hsaco_bytes()[info.code_file_offset..info.code_file_offset + info.code_bytes],
    )
    .expect("decode");
    let b = code
        .iter()
        .position(|i| matches!(i, I::DsReadTr16 { .. }))
        .expect("transpose");
    let wait = code
        .iter()
        .enumerate()
        .skip(b)
        .find(|(_, i)| matches!(i, I::SWaitCnt(_)))
        .expect("lgkm")
        .0;
    let nop = I::SNop { count: 0 };
    for (ip, replacement) in [
        (b - 5, code[b - 4]),
        (b - 1, code[b - 2]),
        (b, nop),
        (b + 1, code[b]),
        (wait, nop),
    ] {
        let mut bad = code.clone();
        bad[ip] = replacement;
        assert!(
            verify_hazards(t, &a.contract().abi, &bad).is_err(),
            "accepted {ip}"
        );
    }
}

#[test]
fn k32_row_major_transpose_matches_cpu() {
    check_layout(P::RowMajor);
}

#[test]
fn k32_pipeline_rejects_bank_aliases_and_early_publication() {
    use amd_isa::AmdInst as I;
    let t = AmdTarget::mi350x();
    for tiles in [2, 4] {
        let p = compile_matrix(
            MatrixPlan {
                n: 128,
                input: T::F16,
            },
            t,
            256,
            S::PanelK32 {
                tiles,
                transfer: P::Pipelined { row_major: true },
            },
        )
        .expect("pipe");
        let a = p.artifact();
        let info = a.hsaco_info();
        let code = decode_program(
            t.arch(),
            &a.hsaco_bytes()[info.code_file_offset..info.code_file_offset + info.code_bytes],
        )
        .expect("decode");
        let barriers: Vec<_> = code
            .iter()
            .enumerate()
            .filter(|(_, i)| matches!(i, I::SBarrier))
            .map(|(i, _)| i)
            .collect();
        assert_eq!(barriers.len(), 3);
        let first = barriers[0];
        let mid = barriers[1];
        let second_load = first + 2 + 4 * usize::from(tiles);
        let nop = I::SNop { count: 0 };
        for (ip, replacement) in [
            (second_load, I::SetM0(Some(amd_isa::Sgpr(10)))),
            (second_load - 1, nop),
            (mid - 4, nop),
            (mid - 3, nop),
            (mid, nop),
            (mid + 1, code[first + 1]),
            (mid + 3, code[first + 3]),
            (barriers[2], nop),
        ] {
            let mut bad = code.clone();
            bad[ip] = replacement;
            assert!(
                verify_hazards(t, &a.contract().abi, &bad).is_err(),
                "accepted {ip}"
            );
        }
    }
}

#[test]
fn k32_pipelined_products() {
    for row_major in [false, true] {
        check_layout(P::Pipelined { row_major });
    }
}

#[test]
fn k32_rejects_unpaired_xor() {
    use amd_isa::AmdInst as I;
    let t = AmdTarget::mi350x();
    let p = compile_matrix(
        MatrixPlan {
            n: 256,
            input: T::F16,
        },
        t,
        256,
        S::PanelK32 {
            tiles: 2,
            transfer: P::GroupedXor,
        },
    )
    .expect("xor");
    let a = p.artifact();
    let info = a.hsaco_info();
    let code = decode_program(
        t.arch(),
        &a.hsaco_bytes()[info.code_file_offset..info.code_file_offset + info.code_bytes],
    )
    .expect("decode");
    let mut count = 0;
    for (ip, op) in code.iter().enumerate() {
        if matches!(op, I::VXorB32 { .. }) {
            let mut bad = code.clone();
            bad.remove(ip);
            assert!(verify_hazards(t, &a.contract().abi, &bad).is_err());
            count += 1;
        }
    }
    assert_eq!(count, 2);
}

#[test]
fn k32_grouped_rows() {
    check_layout(P::Grouped);
    check_layout(P::GroupedXor);
}

fn check_layout(transfer: P) {
    for (input, one) in [(T::F16, 0x3c00u16), (T::Bf16, 0x3f80u16)] {
        for (n, tiles) in [(64usize, 2), (128, 2), (128, 4), (256, 4), (256, 2)] {
            let plan = MatrixPlan { n: n as u32, input };
            let schedule = S::PanelK32 { tiles, transfer };
            if n == 256 && tiles == 2 && !matches!(transfer, P::Grouped | P::GroupedXor) {
                continue;
            }
            if n == 64 && matches!(transfer, P::Pipelined { .. } | P::Grouped | P::GroupedXor) {
                assert!(compile_matrix(plan, AmdTarget::mi350x(), 256, schedule).is_err());
                continue;
            }
            let p = compile_matrix(plan, AmdTarget::mi350x(), 256, schedule).expect("row major");
            let mut rng = 713u32;
            let mut values = || {
                (0..n * n)
                    .map(|_| {
                        rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
                        (rng >> 16) as i32 % 3 - 1
                    })
                    .collect::<Vec<_>>()
            };
            let a = values();
            let b = values();
            let bits = |v: &[i32]| {
                v.iter()
                    .map(|&x| match x {
                        -1 => one | 0x8000,
                        0 => 0,
                        _ => one,
                    })
                    .collect::<Vec<_>>()
            };
            let (x, y) = (bits(&a), bits(&b));
            assert!(p.pack_inputs(&x[1..], &y).is_err());
            assert!(p.pack_inputs(&a, &b).is_err());
            let packed = p.pack_inputs(&x, &y).expect("inputs");
            if transfer == (P::Pipelined { row_major: false }) {
                assert_eq!(packed, plan.pack_inputs_k8(&x, &y).expect("K8"));
            } else {
                assert_eq!(packed, [x, y].concat());
            }
            let bytes = packed
                .into_iter()
                .flat_map(u16::to_le_bytes)
                .collect::<Vec<_>>();
            let (result, _) = simulate_matrix(&p, &bytes).expect("row-major product");
            assert_eq!(result.len(), 4 * n * n);
            for (index, &data) in result.as_chunks::<4>().0.iter().enumerate() {
                let sum = (0..n)
                    .map(|k| a[index / n * n + k] * b[k * n + index % n])
                    .sum::<i32>();
                assert_eq!(
                    data,
                    (sum as f32).to_le_bytes(),
                    "{input:?} {n} {tiles} at {index}"
                );
            }
        }
    }
}

#[test]
fn k32_shared_panels() {
    for input in [T::F16, T::Bf16] {
        for (tiles, transfer) in [
            (2, P::Wave),
            (2, P::Registers),
            (2, P::Direct),
            (2, P::Cooperative),
            (4, P::Wave),
            (4, P::Cooperative),
        ] {
            check(128, input, 256, S::PanelK32 { tiles, transfer });
        }
    }
}

#[test]
fn k32_decoded_product_and_admission() {
    for input in [T::F16, T::Bf16] {
        for (n, block, tiles, depth, prefetch) in [
            (32, 64, 1, 1, false),
            (64, 128, 2, 2, true),
            (128, 128, 2, 4, true),
            (128, 128, 4, 2, true),
            (128, 128, 4, 2, false),
            (128, 128, 2, 2, false),
        ] {
            check(
                n,
                input,
                block,
                S::WaveK32 {
                    tiles,
                    depth,
                    prefetch,
                },
            );
        }
    }
    let s = S::WaveK32 {
        tiles: 1,
        depth: 2,
        prefetch: true,
    };
    for (n, input, target) in [
        (64, T::F16, AmdTarget::mi300x()),
        (32, T::Bf16, AmdTarget::mi350x()),
        (64, T::F32, AmdTarget::mi350x()),
        (64, T::F64, AmdTarget::mi350x()),
    ] {
        assert!(compile_matrix(MatrixPlan { n, input }, target, 64, s).is_err());
    }
}

#[test]
fn k32_packs_lane_boundaries_and_requires_all_four_source_words() {
    let n = 64;
    let t = AmdTarget::mi350x();
    for (input, one) in [(T::F16, 0x3c00u16), (T::Bf16, 0x3f80u16)] {
        let plan = MatrixPlan { n: n as u32, input };
        let p = compile_matrix(
            plan,
            t,
            128,
            S::WaveK32 {
                tiles: 2,
                depth: 2,
                prefetch: true,
            },
        )
        .expect("compile");
        let mut a = vec![0u16; n * n];
        let mut b = a.clone();
        let mut expected = vec![0f32; n * n];
        for k in 0..n {
            a[k * n + k] = one;
            let col = (k * 17 + 3) % n;
            b[k * n + col] = one;
            expected[k * n + col] = 1.;
        }
        let packed = p.pack_inputs(&a, &b).expect("pack");
        assert_ne!(packed, plan.pack_inputs(&a, &b).expect("legacy"));
        for k in 0..n {
            assert_eq!(packed[(k / 8 * n + k) * 8 + k % 8], one);
            assert_eq!(
                packed[n * n + (k / 8 * n + (k * 17 + 3) % n) * 8 + k % 8],
                one
            );
        }
        let bytes = packed
            .into_iter()
            .flat_map(u16::to_le_bytes)
            .collect::<Vec<_>>();
        let (got, _) = simulate_matrix(&p, &bytes).expect("simulate");
        assert_eq!(
            got,
            expected
                .into_iter()
                .flat_map(f32::to_le_bytes)
                .collect::<Vec<_>>()
        );

        let art = p.artifact();
        let mut bad = art.hsaco_bytes().to_vec();
        let name = art.contract().abi.args[0].type_name.as_bytes();
        let start = bad
            .windows(name.len())
            .position(|w| w == name)
            .expect("input type");
        bad[start] = b'x';
        assert!(amd_codegen::verify_hsaco(&bad, t).is_err());
        let i = art.hsaco_info();
        let mut code = decode_program(
            t.arch(),
            &art.hsaco_bytes()[i.code_file_offset..i.code_file_offset + i.code_bytes],
        )
        .expect("decode");
        let pos = code
            .iter()
            .position(|op| matches!(op, AmdInst::GlobalLoadU32x4 { .. }))
            .expect("quad load");
        if let AmdInst::GlobalLoadU32x4 {
            dst,
            vaddr,
            saddr,
            offset,
        } = code[pos]
        {
            code[pos] = AmdInst::GlobalLoadU32x2 {
                dst,
                vaddr,
                saddr,
                offset,
            };
        }
        assert!(verify_hazards(t, &art.contract().abi, &code).is_err());
    }
}

#[test]
fn shared_panels_cross_wave_boundaries() {
    for padded in [false, true] {
        check(32, T::F64, 128, S::Shared { padded });
    }
}
#[test]
fn full_wave_layout_and_double_buffering() {
    for panels in [1, 2, 4] {
        for overlap_reads in [false, true] {
            check(
                64,
                T::F64,
                256,
                S::SharedBlocked {
                    panels,
                    overlap_reads,
                },
            );
        }
    }
    check(128, T::F64, 256, S::SharedMfma);
    for (tiles, fragments) in [(1, 8), (2, 4), (4, 2)] {
        check(64, T::F64, 64, S::Burst { tiles, fragments });
    }
    for input in [T::F64, T::F32, T::F16, T::Bf16] {
        check(
            16,
            input,
            64,
            S::Wave {
                tiles: 1,
                depth: 1,
                prefetch: false,
            },
        );
        check(
            64,
            input,
            128,
            S::Wave {
                tiles: 2,
                depth: 2,
                prefetch: true,
            },
        );
    }
    check(
        64,
        T::F64,
        64,
        S::Wave {
            tiles: 4,
            depth: 8,
            prefetch: true,
        },
    );
}
#[test]
fn reject_illegal_schedule_and_missing_barriers() {
    let plan = MatrixPlan {
        n: 64,
        input: T::F64,
    };
    for schedule in [
        S::Shared { padded: true },
        S::Wave {
            tiles: 2,
            depth: 2,
            prefetch: true,
        },
    ] {
        let t = AmdTarget::mi300x();
        let p = compile_matrix(plan, t, 128, schedule).expect("compile");
        let a = p.artifact();
        let i = a.hsaco_info();
        let mut code = decode_program(
            t.arch(),
            &a.hsaco_bytes()[i.code_file_offset..i.code_file_offset + i.code_bytes],
        )
        .expect("decode");
        let index = code
            .iter()
            .position(|op| matches!(op, AmdInst::SBarrier | AmdInst::SNop { .. }))
            .expect("barrier or drain");
        code[index] = AmdInst::SNop { count: 0 };
        assert!(verify_hazards(t, &a.contract().abi, &code).is_err());
    }
    let schedule = S::Wave {
        tiles: 4,
        depth: 1,
        prefetch: false,
    };
    assert!(compile_matrix(plan, AmdTarget::mi350x(), 128, schedule).is_err());
    assert!(compile_matrix(plan, AmdTarget::rx9070xt_wave64(), 64, schedule).is_err());
}

#[test]
fn row_major_inputs_pack_into_cooperative_fragments() {
    let n = 16;
    for input in [T::F16, T::Bf16] {
        let plan = MatrixPlan { n, input };
        let one = if input == T::F16 {
            0x3c00u16
        } else {
            0x3f80u16
        };
        let a = (0..256)
            .map(|i| if i / 16 == i % 16 { one } else { 0 })
            .collect::<Vec<_>>();
        let b = (0..256)
            .map(|i| if (i * 37 + i / 16) % 7 < 3 { one } else { 0 })
            .collect::<Vec<_>>();
        let x = plan
            .pack_inputs(&a, &b)
            .expect("packed")
            .into_iter()
            .flat_map(u16::to_le_bytes)
            .collect::<Vec<_>>();
        let p = amd_codegen::compile_matrix_auto(plan, AmdTarget::mi350x()).expect("matrix");
        let (y, _) = simulate_matrix(&p, &x).expect("simulate");
        let expected = b
            .iter()
            .flat_map(|&v| if v == one { 1f32 } else { 0f32 }.to_le_bytes())
            .collect::<Vec<_>>();
        assert_eq!(y, expected);
        assert!(plan.pack_inputs(&a[..255], &b).is_err());
        assert!(plan.pack_inputs(&[0u32; 256], &[0u32; 256]).is_err());
    }
}

#[test]
fn measured_profiles_require_the_same_complete_artifact() {
    use amd_codegen::compile_measured_matrix;
    let t = AmdTarget::mi350x();
    for (input, block, schedule, variant) in [
        (
            T::F64,
            128,
            S::Burst {
                tiles: 1,
                fragments: 8,
            },
            "burst_1_8_128",
        ),
        (
            T::F64,
            64,
            S::Wave {
                tiles: 4,
                depth: 8,
                prefetch: true,
            },
            "wave_4_8_64",
        ),
        (
            T::F16,
            256,
            S::PanelK32 {
                tiles: 2,
                transfer: P::GroupedXor,
            },
            "piperowgroupxor",
        ),
        (
            T::Bf16,
            256,
            S::PanelK32 {
                tiles: 4,
                transfer: P::Pipelined { row_major: false },
            },
            "pipetile4",
        ),
    ] {
        let plan = MatrixPlan { n: 512, input };
        let original = compile_matrix(plan, t, block, schedule).expect("reference");
        let mut bytes = original.artifact().hsaco_bytes().to_vec();
        let p = compile_measured_matrix(plan, t, variant, &bytes).expect("recompile");
        assert_eq!(p.schedule(), schedule);
        assert!(compile_measured_matrix(plan, AmdTarget::mi300x(), variant, &bytes).is_err());
        assert!(
            compile_measured_matrix(MatrixPlan { n: 1024, input }, t, variant, &bytes).is_err()
        );
        assert!(compile_measured_matrix(plan, t, "unknown", &bytes).is_err());
        bytes[10] ^= 1;
        assert!(compile_measured_matrix(plan, t, variant, &bytes).is_err());
    }
}
