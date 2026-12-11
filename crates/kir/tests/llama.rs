//! CPU execution of unmodified ggml-cuda kernel entries from the local PTX corpus.

use std::fs;
use std::path::PathBuf;

use Arg::{FastDiv, Word};
use kir::interp::{Launch, run, static_memory};
use kir::ir::{Kernel, Module};
use kir::ptx::{Entry, lower_entry};

const INPUT: u64 = 256;
const OTHER: u64 = 1024;
const OUTPUT: u64 = 2048;

enum Arg {
    Word(u64),
    FastDiv(u32),
}

type UnaryReference = (&'static str, fn(f32) -> f32, u32);
type BinaryReference = (&'static str, fn(f32, f32) -> f32);

fn bits(value: f32) -> u64 {
    u64::from(value.to_bits())
}

fn read_kernel(file: &str, name: &str) -> Kernel {
    let path = PathBuf::from(
        std::env::var_os("KIR_LLAMA_PTX_DIR")
            .expect("set KIR_LLAMA_PTX_DIR to run ignored llama.cpp PTX corpus tests"),
    );
    let path = path.join(format!("llama.cpp_ggml_src_ggml-cuda_{file}.ptx"));
    let source =
        fs::read_to_string(&path).unwrap_or_else(|why| panic!("read {}: {why}", path.display()));
    let entry = read_entry(&source, name);
    lower_entry(&entry).unwrap_or_else(|why| panic!("{file}: {why}"))
}

fn read_entry(source: &str, name: &str) -> Entry {
    kir::ptx::text_entries(source)
        .expect("find original ggml-cuda entries")
        .into_iter()
        .find(|entry| entry.name == name)
        .unwrap_or_else(|| panic!("missing real entry {name}"))
        .parse()
        .expect("normalize original entry")
}

fn pack(kernel: &Kernel, args: &[Arg]) -> Vec<u8> {
    assert_eq!(args.len(), kernel.params.len(), "{}", kernel.name);
    let mut params = vec![0; kernel.layout.param];
    for (param, arg) in kernel.params.iter().zip(args) {
        let start = param.offset as usize;
        let target = &mut params[start..start + param.size];
        match *arg {
            Word(value) => target.copy_from_slice(&value.to_le_bytes()[..param.size]),
            FastDiv(divisor) => {
                // common.cuh init_fastdiv_values packs multiplier, shift, divisor into uint3.
                let shift = u32::BITS - (divisor - 1).leading_zeros();
                let delta = (1u64 << shift) - u64::from(divisor);
                let multiplier = (((1u64 << 32) * delta / u64::from(divisor)) + 1) as u32;
                assert_eq!(target.len(), 12);
                for (bytes, word) in target
                    .as_chunks_mut::<4>()
                    .0
                    .iter_mut()
                    .zip([multiplier, shift, divisor])
                {
                    bytes.copy_from_slice(&word.to_le_bytes());
                }
            }
        }
    }
    params
}

fn execute(
    file: &str,
    name: &str,
    args: &[Arg],
    launch: Launch,
    inputs: &[(u64, &[u8])],
    output_words: usize,
) -> Vec<u32> {
    let module = Module {
        kernels: vec![read_kernel(file, name)],
    };
    let kernel = &module.kernels[0];
    let params = pack(kernel, args);
    let mut memory = static_memory(&module).expect("initialize module storage");
    let start = OUTPUT as usize;
    assert!(
        memory.global.len() <= INPUT as usize,
        "test inputs overlap static data"
    );
    memory.global.resize(start + output_words * 4 + 8, 0xa5);
    for &(address, bytes) in inputs {
        let start = address as usize;
        memory.global[start..start + bytes.len()].copy_from_slice(bytes);
    }
    let before = memory.global.clone();
    run(
        kernel,
        launch,
        &params,
        &mut memory.global,
        &memory.constant,
    )
    .unwrap_or_else(|why| panic!("{file}: {why}"));
    assert_eq!(
        &memory.global[..start],
        &before[..start],
        "{name} changed input data"
    );
    let end = start + 4 * output_words;
    assert_eq!(
        &memory.global[end..],
        &before[end..],
        "{name} wrote past output"
    );
    memory.global[start..end]
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(u32::from_le_bytes)
        .collect()
}

fn bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn compare(name: &str, actual: &[u32], expected: &[f32], tolerance: u32) {
    assert_eq!(actual.len(), expected.len());
    let mut different = 0;
    let mut max_ulp = 0;
    for (i, (&a, &b)) in actual.iter().zip(expected).enumerate() {
        let b = b.to_bits();
        different += usize::from(a != b);
        assert!(f32::from_bits(a).is_finite() && f32::from_bits(b).is_finite());
        assert_eq!(a >> 31, b >> 31, "{name}[{i}] sign");
        let delta = a.abs_diff(b);
        assert!(
            delta <= tolerance,
            "{name}[{i}]: {a:#x} vs {b:#x}, {delta} ULP"
        );
        max_ulp = max_ulp.max(delta);
    }
    println!(
        "{name}: {} cells, {different} different, max {max_ulp} ULP",
        actual.len()
    );
}

#[test]
#[ignore = "requires the local llama-faithful PTX corpus"]
fn llama_real_kernels() {
    let input: Vec<f32> = (0..13).map(|i| (i - 7) as f32 * 0.375).collect();
    let input_bytes = bytes(&input);
    let vector_launch = Launch {
        grid: [2, 1, 1],
        block: [8, 1, 1],
        ..Launch::default()
    };
    let args = [Word(INPUT), Word(OUTPUT), Word(input.len() as u64)];
    let unary: &[UnaryReference] = &[
        ("silu", |x| x / (1.0 + (-x).exp()), 4),
        ("neg", |x| -x, 0),
        ("sin", f32::sin, 2),
    ];
    for &(op, reference, tolerance) in unary {
        let name = format!(
            "_Z15unary_op_kernelIXadL_ZN38_INTERNAL_73964483_8_unary_cu_eb6d5366\
             {}op_{op}EfEEfEvPKT0_PS1_i",
            3 + op.len()
        );
        let actual = execute(
            "unary",
            &name,
            &args,
            vector_launch,
            &[(INPUT, &input_bytes)],
            input.len(),
        );
        let expected: Vec<_> = input.iter().copied().map(reference).collect();
        compare(op, &actual, &expected, tolerance);
        if op == "silu" {
            // The compiled kernel rounds the base-2 exponent before exponentiation.
            let expected: Vec<_> = input
                .iter()
                .map(|&x| {
                    let exponent = -x * std::f32::consts::LOG2_E;
                    let exp = f64::from(exponent).exp2() as f32;
                    x / (1.0 + exp)
                })
                .collect();
            compare("silu PTX evaluation order", &actual, &expected, 0);
        }
    }

    let log_input = [0.125, 0.5, 0.75, 0.984375, 1.0, 1.125, 2.0, 3.75, 16.0];
    let actual = execute(
        "unary",
        "_Z15unary_op_kernelIXadL_ZN38_INTERNAL_73964483_8_unary_cu_eb6d5366\
         6op_logEfEEfEvPKT0_PS1_i",
        &[Word(INPUT), Word(OUTPUT), Word(log_input.len() as u64)],
        vector_launch,
        &[(INPUT, &bytes(&log_input))],
        log_input.len(),
    );
    compare("log", &actual, &log_input.map(f32::ln), 2);
    let ptx_log = log_input.map(|x| (f64::from(x).log2() as f32) * std::f32::consts::LN_2);
    compare("log PTX evaluation order", &actual, &ptx_log, 0);

    let rhs = [1.25, -2.0, 0.5];
    let rhs_bytes = bytes(&rhs);
    let binary: &[BinaryReference] = &[("add", |a, b| a + b), ("mul", |a, b| a * b)];
    for &(op, reference) in binary {
        let name = format!(
            "_Z11k_bin_bcastIXadL_ZN42_INTERNAL_eec8a9e0_11_binbcast_cu_6840010b\
             6op_{op}EffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3_"
        );
        let n = input.len() as u64;
        let args = [
            Word(INPUT),
            Word(OTHER),
            Word(OUTPUT),
            Word(n),
            Word(1),
            Word(1),
            FastDiv(1),
            FastDiv(3),
            FastDiv(1),
            FastDiv(1),
            FastDiv(1),
            Word(n),
            Word(n),
            Word(n),
            Word(1),
            Word(n),
            Word(n),
            Word(n),
            Word(1),
            Word(3),
            Word(3),
            Word(3),
            Word(OTHER),
        ];
        let actual = execute(
            "binbcast",
            &name,
            &args,
            Launch {
                grid: [1; 3],
                ..vector_launch
            },
            &[(INPUT, &input_bytes), (OTHER, &rhs_bytes)],
            input.len(),
        );
        let expected: Vec<_> = input
            .iter()
            .enumerate()
            .map(|(i, &x)| reference(x, rhs[i % rhs.len()]))
            .collect();
        compare(op, &actual, &expected, 0);
    }

    let scale = 1.375f32;
    let bias = -0.75;
    let view = [1.0, -2.5, 0.25, 99.0, 99.0, -4.5, 6.0, 7.25];
    let actual = execute(
        "scale",
        "_Z9scale_f32IfEvPKT_PS0_ffj5uint3S4_S4_jjjjjj",
        &[
            Word(INPUT),
            Word(OUTPUT),
            Word(bits(scale)),
            Word(bits(bias)),
            Word(6),
            FastDiv(3),
            FastDiv(2),
            FastDiv(1),
            Word(5),
            Word(10),
            Word(10),
            Word(3),
            Word(6),
            Word(6),
        ],
        vector_launch,
        &[(INPUT, &bytes(&view))],
        6,
    );
    let expected: Vec<_> = view[..3]
        .iter()
        .chain(&view[5..])
        .map(|&x| scale * x + bias)
        .collect();
    compare("scale", &actual, &expected, 0);

    let half_words: [u16; 7] = [0x3c00, 0xc100, 0x7bff, 0x0001, 0x8000, 0x4000, 0x3555];
    let half_bytes: Vec<_> = half_words
        .iter()
        .flat_map(|word| word.to_le_bytes())
        .collect();
    let actual = execute(
        "cpy",
        "_Z21cpy_scalar_contiguousI6__halffEvPKcPcl",
        &[Word(INPUT), Word(OUTPUT), Word(half_words.len() as u64)],
        vector_launch,
        &[(INPUT, &half_bytes)],
        half_words.len(),
    );
    let expected = [
        1.0,
        -2.5,
        65_504.0,
        2.0f32.powi(-24),
        -0.0,
        2.0,
        1365.0 / 4096.0,
    ];
    compare("cpy_half_to_f32", &actual, &expected, 0);

    let rows = [2u32, 0, 2];
    let indexes: Vec<_> = rows.iter().flat_map(|row| row.to_le_bytes()).collect();
    let matrix: Vec<_> = (0..15).map(|i| i as f32 * 1.5 - 8.0).collect();
    let actual = execute(
        "getrows",
        "_Z16k_get_rows_floatIffEvPKT_PKiPT0_ll5uint3mmmmmmmmm",
        &[
            Word(INPUT),
            Word(OTHER),
            Word(OUTPUT),
            Word(5),
            Word(1),
            FastDiv(1),
            Word(5),
            Word(15),
            Word(15),
            Word(20),
            Word(60),
            Word(60),
            Word(1),
            Word(3),
            Word(3),
        ],
        Launch {
            grid: [3, 1, 1],
            block: [8, 1, 1],
            ..Launch::default()
        },
        &[(INPUT, &bytes(&matrix)), (OTHER, &indexes)],
        15,
    );
    let expected: Vec<_> = rows
        .iter()
        .flat_map(|&row| {
            let i = row as usize * 5;
            matrix[i..i + 5].iter().copied()
        })
        .collect();
    compare("get_rows", &actual, &expected, 0);

    let cols = 35;
    let matrix: Vec<_> = (0..2 * cols)
        .map(|i| ((i * 13 + 19) % 97) as f32 - 51.0)
        .collect();
    let actual = execute(
        "argmax",
        "_Z10argmax_f32PKfPil",
        &[Word(INPUT), Word(OUTPUT), Word(cols as u64)],
        Launch {
            grid: [2, 1, 1],
            block: [64, 1, 1],
            ..Launch::default()
        },
        &[(INPUT, &bytes(&matrix))],
        2,
    );
    let expected: Vec<_> = matrix
        .chunks_exact(cols)
        .map(|row| {
            row.iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .expect("nonempty row")
                .0 as u32
        })
        .collect();
    assert_eq!(actual, expected, "argmax");
    println!("argmax: {} cells, 0 different", actual.len());

    let row: Vec<_> = (0..28).map(|i| (i % 9 - 5) as f32 * 0.5).collect();
    let eps = 1.0 / 128.0;
    let n = row.len() as u64;
    let actual = execute(
        "norm",
        "_Z12rms_norm_f32IfLi32ELi1ELb1ELb0ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3\
         S6_S6_S6_PKT6_lllS6_S6_S6_S6_f",
        &[
            Word(INPUT),
            Word(OUTPUT),
            Word(n),
            Word(1),
            Word(1),
            Word(n),
            Word(n),
            Word(n),
            Word(bits(eps)),
            Word(0),
            Word(0),
            Word(0),
            Word(0),
            FastDiv(1),
            FastDiv(1),
            FastDiv(1),
            FastDiv(1),
            Word(0),
            Word(0),
            Word(0),
            Word(0),
            FastDiv(1),
            FastDiv(1),
            FastDiv(1),
            FastDiv(1),
            Word(bits(1.0)),
        ],
        Launch {
            block: [32, 1, 1],
            ..Launch::default()
        },
        &[(INPUT, &bytes(&row))],
        row.len(),
    );
    let mean_sq = row.iter().map(|x| x * x).sum::<f32>() / row.len() as f32;
    let expected: Vec<_> = row.iter().map(|x| x / (mean_sq + eps).sqrt()).collect();
    compare("rms_norm", &actual, &expected, 3);
    // The chosen squared values sum exactly in either reduction order.
    let inverse_rms = f64::from(mean_sq + eps).sqrt().recip() as f32;
    let expected: Vec<_> = row.iter().map(|x| x * inverse_rms).collect();
    compare("rms_norm PTX evaluation order", &actual, &expected, 0);
}
