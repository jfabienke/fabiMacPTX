// SPDX-License-Identifier: MIT OR Apache-2.0
//! Independent, exactly representable tile oracle in CUDA memory order.
use kir::interp::{Launch, pack_params, run};
use kir::ir::Module;
use kir_runtime::amd::{AmdCompiler, TensorPlan, TensorProgram, simulate_tensor};

pub const MMA: &str = include_str!("../../../../examples/ptx/tensor_mma.ptx");
pub const WMMA: &str = include_str!("../../../../examples/ptx/tensor_wmma.ptx");

pub fn source(dense: bool, bf: bool) -> String {
    if !dense {
        return if bf {
            MMA.replace(".f16.f16.", ".bf16.bf16.")
        } else {
            MMA.into()
        };
    }
    if !bf {
        return WMMA.into();
    }
    let mut s = WMMA
        .replace(".f16 ", ".bf16 ")
        .replace(".f32.f32", ".f32.bf16.bf16.f32");
    for r in ["a", "b"] {
        s = s
            .replace(&format!("%{r}<8>"), &format!("%{r}<4>"))
            .replace(&format!(", %{r}4, %{r}5, %{r}6, %{r}7"), "");
    }
    s
}

pub fn compile(
    dense: bool,
    bf: bool,
    compiler: AmdCompiler,
) -> Result<TensorProgram, Box<dyn std::error::Error>> {
    let source = source(dense, bf);
    let entry = if dense { "tensor_wmma" } else { "tensor_mma" };
    let program = compiler.compile_ptx_tensor(&source, entry)?;
    assert_eq!(
        program.plan().input(),
        if bf {
            kir::ir::Matrix::Bf16
        } else {
            kir::ir::Matrix::F16
        }
    );
    let module = kir::ptx::lower(source.as_str())?;
    let roundtrip = module.to_string().parse::<Module>()?;
    assert_eq!(roundtrip, module);
    assert_eq!(
        TensorPlan::from_kernel(roundtrip.kernel(entry).ok_or("missing entry")?)?,
        program.plan()
    );
    Ok(program)
}

pub fn check(
    p: &TensorProgram,
    dense: bool,
    bf: bool,
    seed: u32,
) -> Result<[Vec<u8>; 4], Box<dyn std::error::Error>> {
    let mut state = seed;
    let mut next = || {
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        ((state >> 16) % 7) as i32 - 3
    };
    let n = if dense { 16 } else { 8 };
    let mut a = vec![0; 512];
    let mut b = vec![0; 32 * n];
    let mut c = vec![0; 64 * n];
    let mut d = vec![0; 64 * n];
    let mut left = [[0; 16]; 16];
    let mut right = [[0; 16]; 16];
    for (is_b, buf, matrix) in [(false, &mut a, &mut left), (true, &mut b, &mut right)] {
        for (i, out) in buf.as_chunks_mut::<2>().0.iter_mut().enumerate() {
            let width = if is_b { 4 } else { 8 };
            let lane = i / width;
            let index = i % width;
            let (r, k) = if dense {
                (i / 16, i % 16)
            } else {
                (
                    lane / 4 + if !is_b && index & 2 != 0 { 8 } else { 0 },
                    2 * (lane % 4) + index % 2 + 8 * (index / (width / 2)),
                )
            };
            let v = next();
            matrix[r][k] = v;
            let bits = if bf {
                ((v as f32).to_bits() >> 16) as u16
            } else {
                [0, 0x3c00, 0x4000, 0x4200][v.unsigned_abs() as usize]
                    | if v < 0 { 0x8000 } else { 0 }
            };
            out.copy_from_slice(&bits.to_le_bytes());
        }
    }
    for (i, (ci, di)) in c
        .as_chunks_mut::<4>()
        .0
        .iter_mut()
        .zip(d.as_chunks_mut::<4>().0)
        .enumerate()
    {
        let (r, col) = if dense {
            (i / n, i % n)
        } else {
            (i / 16 + 8 * ((i / 2) % 2), 2 * ((i / 4) % 4) + i % 2)
        };
        let bias = i as f32 * 0.25 - 30.5;
        let dot: i32 = left[r].iter().zip(right[col]).map(|(x, y)| x * y).sum();
        ci.copy_from_slice(&bias.to_le_bytes());
        di.copy_from_slice(&(bias + dot as f32).to_le_bytes());
    }
    let module = kir::ptx::lower(source(dense, bf).as_str())?;
    let kernel = &module.kernels[0];
    let mut memory = [a.as_slice(), &b, &c].concat();
    let start = memory.len();
    let params = pack_params(kernel, &[0, 512, 512 + b.len() as u64, start as u64])?;
    memory.resize(start + d.len(), 0x5a);
    run(
        kernel,
        Launch {
            block: [32, 1, 1],
            ..Launch::default()
        },
        &params,
        &mut memory,
        &[],
    )?;
    assert_eq!(&memory[start..], d, "KIR CPU vs host");
    let (actual, report) = simulate_tensor(p, &a, &b, &c)?;
    assert_eq!(report.waves_executed, 1);
    assert_eq!(actual, d, "decoded MFMA vs host");
    Ok([a, b, c, d])
}
