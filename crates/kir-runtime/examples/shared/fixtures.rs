//! Host oracles are independent of KIR execution and compare the entire allocation image.
use super::Result;
use kir::interp::{Launch, pack_params};
use kir::ir::{Kernel, Module};

pub struct Case {
    pub kernel: Kernel,
    pub launch: Launch,
    pub params: Vec<u8>,
    pub pointer_offsets: Vec<usize>,
    pub allocations: Vec<(usize, usize)>,
    pub input: Vec<u8>,
    pub expected: Vec<Vec<u8>>,
}

fn word(image: &mut [u8], at: usize, bits: u32) {
    image[at..at + 4].copy_from_slice(&bits.to_le_bytes());
}

fn vector_builder() -> Result<Kernel> {
    let mut b = kir_runtime::KernelBuilder::new("vec_add");
    let a = b.input::<f32>("a");
    let y = b.input::<f32>("b");
    let z = b.inout::<f32>("c");
    let i = b.global_id_x_i32();
    let x = b.load(a, i);
    let v = b.load(y, i);
    let sum = b.add(x, v);
    b.store(z, i, sum);
    Ok(b.finish()?.kernel().clone())
}

// One lane makes even the last-word overlap deterministic. X and Y are
// 64-word views. Aliased views share a single backing allocation.
fn reload(name: &str) -> Result<Case> {
    let module: Module =
        include_str!("../../../../benchmarks/shared/fixtures/load_store_load.kir").parse()?;
    let kernel = module
        .kernel("load_store_load")
        .ok_or("missing reload")?
        .clone();
    let (x, z) = (256, 1280);
    let (y, offset, mut allocations) = match name {
        "disjoint" => (768, 0, vec![(x, 256), (768, 256)]),
        "same_view" => (x, 0, vec![(x, 256)]),
        "one_word" => (x + 252, 63, vec![(x, 508)]),
        _ => return Err("unknown reload fixture".into()),
    };
    allocations.push((z, 4));
    let params = pack_params(&kernel, &[x as u64, y as u64, z as u64, offset as u64])?;
    let mut input = vec![0xa5; 1792];
    let read = x + 4 * offset;
    word(&mut input, read, u32::MAX);
    let mut expected = input.clone();
    word(&mut expected, y, 7);
    let after = if read == y { 7 } else { u32::MAX };
    word(&mut expected, z, u32::MAX.wrapping_add(after));
    Ok(Case {
        kernel,
        launch: Launch {
            grid: [1; 3],
            block: [1; 3],
            ..Launch::default()
        },
        params,
        pointer_offsets: vec![0, 8, 16],
        allocations,
        input,
        expected: vec![expected],
    })
}

// A two-lane atomic fetch-add admits either order but never duplicate tickets.
fn tickets() -> Result<Case> {
    let module: Module =
        include_str!("../../../../benchmarks/shared/fixtures/tickets.kir").parse()?;
    let kernel = module.kernel("tickets").ok_or("missing tickets")?.clone();
    let params = pack_params(&kernel, &[256, 768])?;
    let mut input = vec![0xa5; 1280];
    word(&mut input, 256, 0);
    let mut expected = Vec::new();
    for first in [0, 1] {
        let mut image = input.clone();
        word(&mut image, 256, 2);
        word(&mut image, 768, first);
        word(&mut image, 772, 1 - first);
        expected.push(image);
    }
    Ok(Case {
        kernel,
        launch: Launch {
            block: [2, 1, 1],
            ..Launch::default()
        },
        params,
        pointer_offsets: vec![0, 8],
        allocations: vec![(256, 4), (768, 8)],
        input,
        expected,
    })
}

pub fn fixture(name: &str) -> Result<Case> {
    let kernel = match name {
        "disjoint" | "same_view" | "one_word" => return reload(name),
        "tickets" => return tickets(),
        "logical_warps" => return logical_warps(),
        "partial_down" | "partial_self" | "shared_reverse" => return exchange(name),
        "fma_boundary" => return fma_boundary(),
        "wmma_layout" => return tile(),
        "ordered_alias" => {
            use kir::ir::{Op, Ordering};
            let mut c = reload("same_view")?;
            let mut stored = false;
            for i in &mut c.kernel.blocks[0].insts {
                match &mut i.op {
                    Op::Store(m) if !stored => {
                        m.order = Ordering::Release;
                        stored = true;
                    }
                    Op::Load(m) if stored => {
                        m.order = Ordering::Acquire;
                        return Ok(c);
                    }
                    _ => {}
                }
            }
            return Err("missing store/load ordering pair".into());
        }
        "vec_add_native" => vector_builder()?,
        _ => {
            let module: Module = match name {
                "vec_add" => include_str!("../../../../examples/kir/vec_add.kir").parse()?,
                "saxpy" | "saxpy_alias" => {
                    include_str!("../../../../examples/kir/saxpy.kir").parse()?
                }
                "vec_add_ptx" => kir::ptx::lower(include_str!(
                    "../../../../benchmarks/shared/fixtures/vec_add.ptx"
                ))?,
                "vec_add_air" => {
                    kir::air::lower(include_str!("../../../../examples/air/pointwise.ll"))?
                }
                _ => return Err("unknown fixture".into()),
            };
            module
                .kernel(if matches!(name, "saxpy" | "saxpy_alias") {
                    "saxpy"
                } else {
                    "vec_add"
                })
                .ok_or("missing entry")?
                .clone()
        }
    };
    let mut input = vec![0xa5; 1792];
    let alias = name == "saxpy_alias";
    let (x, y, z) = (256, if alias { 256 } else { 768 }, 1280);
    let mut allocations = vec![(x, 256)];
    if !alias {
        allocations.push((y, 256));
    }
    let (args, pointer_offsets) = if matches!(name, "saxpy" | "saxpy_alias") {
        (
            vec![61, u64::from(2_f32.to_bits()), x as u64, y as u64],
            vec![8, 16],
        )
    } else {
        allocations.push((z, 256));
        (vec![x as u64, y as u64, z as u64], vec![0, 8, 16])
    };
    let params = pack_params(&kernel, &args)?;
    let mut expected = input.clone();
    for i in 0..64 {
        let a = i as f32 - 33.;
        let b = if alias { a } else { i as f32 * 0.25 };
        for image in [&mut input, &mut expected] {
            word(image, x + 4 * i, a.to_bits());
            word(image, y + 4 * i, b.to_bits());
        }
        if !matches!(name, "saxpy" | "saxpy_alias") {
            word(&mut expected, z + 4 * i, (a + b).to_bits());
        } else if i < 61 {
            word(&mut expected, y + 4 * i, (2. * a + b).to_bits());
        }
    }
    Ok(Case {
        kernel,
        launch: Launch {
            grid: [1; 3],
            block: [64, 1, 1],
            ..Launch::default()
        },
        params,
        pointer_offsets,
        allocations,
        input,
        expected: vec![expected],
    })
}

#[test]
fn ticket_oracle_rejects_duplicates_and_lost_updates() -> Result<()> {
    let c = tickets()?;
    for (count, a, b, allowed) in [
        (2, 0, 1, true),
        (2, 1, 0, true),
        (2, 0, 0, false),
        (2, 1, 1, false),
        (1, 0, 1, false),
    ] {
        let mut got = c.input.clone();
        word(&mut got, 256, count);
        word(&mut got, 768, a);
        word(&mut got, 772, b);
        assert_eq!(c.expected.contains(&got), allowed);
    }
    Ok(())
}

// Two logical warps share a CDNA wave. Only lane 3 of the second warp
// votes true. Each warp also fetches its own lane zero's global index.
fn logical_warps() -> Result<Case> {
    let source: Module = include_str!("../../../../examples/kir/logical_warps.kir").parse()?;
    let kernel = source.kernels[0].clone();
    let input = vec![0xa5; 768];
    let mut expected = input.clone();
    for i in 0..64 {
        let base = if i < 32 { 0 } else { (8 << 8) | (32 << 1) };
        word(&mut expected, 256 + 4 * i, base | (i % 32) as u32);
    }
    Ok(Case {
        params: pack_params(&kernel, &[256])?,
        kernel,
        launch: Launch {
            block: [16, 4, 1],
            ..Launch::default()
        },
        pointer_offsets: vec![0],
        allocations: vec![(256, 256)],
        input,
        expected: vec![expected],
    })
}

fn exchange(name: &str) -> Result<Case> {
    let partial = name != "shared_reverse";
    let zero = name == "partial_down";
    let (source, n) = if partial {
        (
            include_str!("../../../../examples/kir/partial_down.kir").replace(
                "shuffle down ",
                if zero {
                    "shuffle down_zero "
                } else {
                    "shuffle down "
                },
            ),
            4,
        )
    } else {
        // Cross a logical warp boundary through shared memory.
        (
            include_str!("../../../../examples/kir/shared_reverse.kir")
                .replace("shared_reverse 32 ", "shared_reverse 256 ")
                .replace("const 0x7\n", "const 0x3f\n"),
            64,
        )
    };
    let module: Module = source.parse()?;
    let kernel = module.kernels[0].clone();
    let mut input = vec![0xa5; 1280];
    for i in 0..n {
        word(&mut input, 256 + 4 * i, 10 + i as u32);
    }
    let mut expected = input.clone();
    for i in 0..n {
        let value = if partial {
            if i + 1 < n {
                11 + i as u32
            } else if zero {
                0
            } else {
                10 + i as u32
            }
        } else {
            10 + (n - 1 - i) as u32
        };
        word(&mut expected, 768 + 4 * i, value);
    }
    Ok(Case {
        params: pack_params(&kernel, &[256, 768])?,
        kernel,
        launch: Launch {
            block: [n as u32, 1, 1],
            ..Launch::default()
        },
        pointer_offsets: vec![0, 8],
        allocations: vec![(256, n * 4), (768, n * 4)],
        input,
        expected: vec![expected],
    })
}

fn fma_boundary() -> Result<Case> {
    let mut c = fixture("saxpy")?;
    // (1+2^-23)(1-2^-23) - 1 = -2^-46. Rounding the product first gives zero.
    c.params = pack_params(&c.kernel, &[61, 0x3f80_0001, 256, 768])?;
    let triples = [
        (0x3f7f_fffe, 0xbf80_0000, 0xa880_0000),
        (0xbf7f_fffe, 0x3f80_0000, 0x2880_0000),
        (0x8000_0000, 0x8000_0000, 0x8000_0000),
        (0x7f7f_ffff, 0, 0x7f80_0000),
    ];
    for i in 0..64 {
        let (x, y, z) = triples[i % triples.len()];
        word(&mut c.input, 256 + 4 * i, x);
        word(&mut c.input, 768 + 4 * i, y);
        word(&mut c.expected[0], 256 + 4 * i, x);
        word(&mut c.expected[0], 768 + 4 * i, if i < 61 { z } else { y });
    }
    Ok(c)
}

// A is a cyclic permutation. B is asymmetric and column-major. C and D
// are row-major. The dot product selects exactly one element of B.
fn tile() -> Result<Case> {
    let m = kir::ptx::lower(include_str!("../../../../examples/ptx/tensor_wmma.ptx"))?;
    // Import once through the same strict portable CSE used by Device.
    // All three targets and the reference interpreter see this exact KIR.
    use kir_runtime::{
        Binding::{InOut, Input},
        Dtype::{F32, U32},
        VerifiedKernel,
    };
    let kernel = VerifiedKernel::import(
        m,
        "tensor_wmma",
        vec![Input(U32), Input(U32), Input(F32), InOut(F32)],
    )?
    .optimized(false)?
    .kernel()
    .clone();
    let mut input = vec![0xa5; 4096];
    let half = [0u16, 0x3c00, 0x4000, 0x4200];
    let b = |k: usize, col: usize| (3 * k + col + col / 4) % 4;
    for r in 0..16 {
        for col in 0..16 {
            let a = 256 + 2 * (r * 16 + col);
            input[a..a + 2].copy_from_slice(&half[usize::from(col == (r + 3) % 16)].to_le_bytes());
            let j = 1024 + 2 * (col * 16 + r);
            input[j..j + 2].copy_from_slice(&half[b(r, col)].to_le_bytes());
            word(
                &mut input,
                1792 + 4 * (r * 16 + col),
                ((r * 16 + col) as f32 * 0.25).to_bits(),
            );
        }
    }
    let mut expected = input.clone();
    for i in 0..256 {
        let y = b((i / 16 + 3) % 16, i % 16) as f32 + i as f32 * 0.25;
        word(&mut expected, 2816 + 4 * i, y.to_bits());
    }
    Ok(Case {
        params: pack_params(&kernel, &[256, 1024, 1792, 2816])?,
        kernel,
        launch: Launch {
            block: [32, 1, 1],
            ..Launch::default()
        },
        pointer_offsets: vec![0, 8, 16, 24],
        allocations: vec![(256, 512), (1024, 512), (1792, 1024), (2816, 1024)],
        input,
        expected: vec![expected],
    })
}

#[test]
fn partial_warp_zero_fill_requires_explicit_policy() -> Result<()> {
    for name in ["partial_down", "partial_self"] {
        let c = fixture(name)?;
        let mut got = c.input;
        kir::interp::run(&c.kernel, c.launch, &c.params, &mut got, &[])?;
        assert_eq!(got, c.expected[0]);
    }
    Ok(())
}

#[test]
fn tile_oracle_distinguishes_transpose_and_missing_accumulator() -> Result<()> {
    let c = tile()?;
    // D[0,4] = B[3,4] + C[0,4] = 2 + 1. Treating B as row-major
    // instead selects B[4,3] = 3. Omitting C returns 2.
    let at = c.allocations[3].0 + 4 * 4;
    let bytes = &c.expected[0][at..at + 4];
    assert_eq!(bytes, 3.0f32.to_le_bytes());
    assert_ne!(bytes, 4.0f32.to_le_bytes());
    assert_ne!(bytes, 2.0f32.to_le_bytes());
    Ok(())
}
