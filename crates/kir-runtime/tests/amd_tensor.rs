// SPDX-License-Identifier: MIT OR Apache-2.0
#[path = "../examples/tensor/fixture.rs"]
mod fixture;
use fixture::{MMA, WMMA};
use kir_runtime::amd::{AmdCompiler, simulate_tensor};

#[test]
fn ptx_tiles_match_cpu_and_decoded_mfma() -> Result<(), Box<dyn std::error::Error>> {
    for compiler in [AmdCompiler::mi350x(64), AmdCompiler::mi300x(64)] {
        for dense in [true, false] {
            for bf in [false, true] {
                let p = fixture::compile(dense, bf, compiler)?;
                let art = p.artifact();
                assert_eq!(art.contract().logical_width, 32);
                assert_eq!(art.contract().max_grid_x, 1);
                assert_eq!(art.hsaco_info().metadata_arg_count, 4);
                let mut contract = art.contract().clone();
                contract.max_grid_x = 2;
                assert!(
                    amd_codegen::verify_hsaco_against_contract(
                        art.hsaco_bytes(),
                        art.target(),
                        &contract
                    )
                    .is_err()
                );
                let info = art.hsaco_info();
                let code = &art.hsaco_bytes()
                    [info.code_file_offset..info.code_file_offset + info.code_bytes];
                let kind = if bf {
                    amd_isa::Mfma::Bf16
                } else {
                    amd_isa::Mfma::F16
                };
                let ops = amd_isa::decode_program(art.target().arch(), code)?;
                let kinds: Vec<_> = ops
                    .iter()
                    .filter_map(|op| match op {
                        amd_isa::AmdInst::Matrix { kind, .. } => Some(*kind),
                        _ => None,
                    })
                    .collect();
                assert_eq!(kinds, [kind]);
                assert_eq!(p.grid(p.plan().byte_lengths(), 32)?, 1);
                assert!(p.grid(p.plan().byte_lengths(), 16).is_err());
                assert!(simulate_tensor(&p, &[], &[], &[]).is_err());
                for seed in [42, 777, 0x1234abcd] {
                    fixture::check(&p, dense, bf, seed)?;
                }
            }
        }
    }
    Ok(())
}

#[test]
fn reject_incomplete_or_reordered_tiles() {
    let compiler = AmdCompiler::mi350x(64);
    for source in [
        MMA.replace("%lane, 8", "%lane, 16"),
        MMA.replace("%b0, %b1}, {%c0", "%b1, %b0}, {%c0"),
        MMA.replace(".f16.f16.", ".s8.s8."),
        MMA.replace("st.global.v4.f32 [%p3]", "st.global.v4.f32 [%p2]"),
        MMA.replace("ret;", "st.global.f32 [%p3], %d1; ret;"),
        MMA.replace("ret;", "bar.sync 0; ret;"),
    ] {
        assert!(
            compiler.compile_ptx_tensor(&source, "tensor_mma").is_err(),
            "{source}"
        );
    }
    for source in [
        WMMA.replace(", 16;", ", 32;"),
        WMMA.replace(".col.m16n16k16.", ".row.m16n16k16."),
        WMMA.replace("[%p0]", "[%p1]"),
        WMMA.replace(
            "%d0, %d1, %d2, %d3, %d4, %d5, %d6, %d7}, 16",
            "%d0, %d1, %d2, %d3, %d4, %d5, %d6, %d6}, 16",
        ),
    ] {
        assert!(
            compiler.compile_ptx_tensor(&source, "tensor_wmma").is_err(),
            "{source}"
        );
    }
    assert!(
        AmdCompiler::mi350x(128)
            .compile_ptx_tensor(MMA, "tensor_mma")
            .is_err()
    );
    assert!(
        AmdCompiler::rx9070xt_wave64(64)
            .compile_ptx_tensor(MMA, "tensor_mma")
            .is_err()
    );
}

#[test]
fn k_panels_preserve_accumulator_and_panel_identity() -> Result<(), Box<dyn std::error::Error>> {
    use kir::interp::{Launch, pack_params, run};
    for (dense, source, entry) in [
        (
            true,
            include_str!("../../../examples/ptx/tensor_wmma_k32.ptx"),
            "tensor_wmma",
        ),
        (
            false,
            include_str!("../../../examples/ptx/tensor_mma_k32.ptx"),
            "tensor_mma",
        ),
    ] {
        for compiler in [AmdCompiler::mi350x(64), AmdCompiler::mi300x(64)] {
            let stale = source.replace("}, {%d0,", "}, {%c0,");
            assert!(compiler.compile_ptx_tensor(&stale, entry).is_err());
            for offset in ["0", "32", "1024"] {
                assert!(
                    compiler
                        .compile_ptx_tensor(&source.replace("+512]", &format!("+{offset}]")), entry)
                        .is_err()
                );
            }
            for bf in [false, true] {
                let mut src = source.to_owned();
                if bf && dense {
                    src = src
                        .replace(".f16 ", ".bf16 ")
                        .replace(".f32.f32", ".f32.bf16.bf16.f32");
                    for r in ["a", "b"] {
                        src = src
                            .replace(&format!("%{r}<8>"), &format!("%{r}<4>"))
                            .replace(&format!(", %{r}4, %{r}5, %{r}6, %{r}7"), "");
                    }
                } else if bf {
                    src = src.replace(".f16.f16.", ".bf16.bf16.");
                }
                let p = compiler.compile_ptx_tensor(&src, entry)?;
                assert_eq!(p.plan().panels(), 2);
                let single = fixture::compile(dense, bf, compiler)?;
                let [a, b, c, d] = fixture::check(&single, dense, bf, 123)?;
                let [x, y, _, e] = fixture::check(&single, dense, bf, 456)?;
                let a = [a, x].concat();
                let b = [b, y].concat();
                let (got, _) = simulate_tensor(&p, &a, &b, &c)?;
                for (((got, d), e), bias) in got
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .zip(d.as_chunks::<4>().0)
                    .zip(e.as_chunks::<4>().0)
                    .zip(c.as_chunks::<4>().0)
                {
                    assert_eq!(
                        f32::from_le_bytes(*got),
                        f32::from_le_bytes(*d) + f32::from_le_bytes(*e) - f32::from_le_bytes(*bias)
                    );
                }
                let m = kir::ptx::lower(src.as_str())?;
                let k = &m.kernels[0];
                let mut arena = [a.as_slice(), &b, &c].concat();
                let start = arena.len();
                let params = pack_params(
                    k,
                    &[0, a.len() as u64, (a.len() + b.len()) as u64, start as u64],
                )?;
                arena.resize(start + got.len(), 0x5a);
                run(
                    k,
                    Launch {
                        block: [32, 1, 1],
                        ..Launch::default()
                    },
                    &params,
                    &mut arena,
                    &[],
                )?;
                assert_eq!(&arena[start..], got);
                if dense {
                    let contiguous = src
                        .replace("+512]", "+32]")
                        .lines()
                        .map(|line| {
                            if line.contains("wmma.load.a.") || line.contains("wmma.load.b.") {
                                line.replace(", 16;", ", 32;")
                            } else {
                                line.to_owned()
                            }
                        })
                        .collect::<Vec<_>>()
                        .join("\n");
                    let p = compiler.compile_ptx_tensor(&contiguous, entry)?;
                    assert_eq!(p.plan().leading_dimension(), 32);
                    let interleave = |buf: &[u8]| {
                        let (lo, hi) = buf.split_at(512);
                        lo.chunks(32)
                            .zip(hi.chunks(32))
                            .flat_map(|(a, b)| a.iter().chain(b).copied())
                            .collect::<Vec<_>>()
                    };
                    let (result, _) = simulate_tensor(&p, &interleave(&a), &interleave(&b), &c)?;
                    assert_eq!(got, result);
                }
            }
        }
    }
    Ok(())
}

#[test]
fn dense_tiles_match_independent_row_column_products() -> Result<(), Box<dyn std::error::Error>> {
    use kir::ir::Matrix;
    for (source, entry, input, side, depth) in [
        (
            include_str!("../../../examples/ptx/tensor_wmma_f64.ptx"),
            "tensor_wmma_f64",
            Matrix::F64,
            8,
            4,
        ),
        (
            include_str!("../../../examples/ptx/tensor_wmma_tf32.ptx"),
            "tensor_wmma_tf32",
            Matrix::Tf32,
            16,
            8,
        ),
        (
            include_str!("../../../examples/ptx/tensor_wmma_u8.ptx"),
            "tensor_wmma_u8",
            Matrix::U8,
            16,
            16,
        ),
    ] {
        let term = |i: usize, j: usize| {
            if input == Matrix::U8 {
                ((i * 73 + j * 59 + 201) % 256) as i32
            } else {
                ((i * 11 + j * 7) % 29) as i32 - 14
            }
        };
        let encode = |v: i32, acc: bool| match input {
            Matrix::U8 if !acc => vec![v as u8],
            Matrix::U8 => v.to_le_bytes().to_vec(),
            Matrix::F64 => f64::from(v).to_le_bytes().to_vec(),
            _ => (v as f32).to_le_bytes().to_vec(),
        };
        let mut a = vec![];
        let mut b = vec![];
        let mut c = vec![];
        let mut expected = vec![];
        for i in 0..side {
            for j in 0..depth {
                a.extend(encode(term(i, j), false));
                b.extend(encode(term(j, i), false));
            }
            for j in 0..side {
                let bias = (i * side + j) as i32 - 200;
                let dot = (0..depth).map(|k| term(i, k) * term(k, j)).sum::<i32>();
                c.extend(encode(bias, true));
                expected.extend(encode(bias + dot, true));
            }
        }
        for compiler in [AmdCompiler::mi300x(64), AmdCompiler::mi350x(64)] {
            let p = compiler.compile_ptx_tensor(source, entry)?;
            assert_eq!(p.plan().input(), input);
            assert_eq!(
                p.plan().byte_lengths(),
                [a.len(), b.len(), c.len(), expected.len()]
            );
            let (got, _) = simulate_tensor(&p, &a, &b, &c)?;
            assert_eq!(got, expected, "{entry}");
            let invalid = source.replace(&format!("[%p0], {depth};"), "[%p0], 1;");
            assert!(compiler.compile_ptx_tensor(&invalid, entry).is_err());
        }
    }
    Ok(())
}
