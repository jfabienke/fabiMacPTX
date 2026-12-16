// SPDX-License-Identifier: MIT OR Apache-2.0
#![cfg(feature = "o3-loops")]

use agx_codegen::{
    AgxInst, FpPolicy, LowerConfig, OptLevel, ScoreboardPolicy, SimMemory, decode_program,
    isa::WarpOp, lower_kir::specialize_launch, lower_kir_kernel, simulate_binary,
};
use kir::interp::{FloatMode, Launch, run_with_float_mode};
use kir::ir::Module;

const AIR: &str = include_str!("../../../benchmarks/cuda/workloads/scaling.ll");

fn config() -> LowerConfig {
    LowerConfig {
        opt_level: OptLevel::O3 {
            fp_policy: FpPolicy::Strict,
            schedule: None,
            scoreboard: ScoreboardPolicy::BatchSlotZero,
        },
        ..Default::default()
    }
}

// Exercise the unmodified AIR interpreter and both generic and launch-bound
// G13 paths on cancellation-sensitive inputs. Compare every byte, including
// the poison beyond the output range.
fn check(m: &Module, name: &str, n: u32, threads: u32, bound: bool) -> Vec<AgxInst> {
    let k = m.kernel(name).expect("kernel");
    let block = [threads, 1, 1];
    let mut words = vec![0, 0, 131072, 0, 262144, 0, n];
    let params: Vec<_> = words.iter().copied().flat_map(u32::to_le_bytes).collect();
    words.extend(block);
    let mut mem = SimMemory::new(0, 270336, words, k.layout.shared);
    mem.device.fill(0x5a);
    for i in 0..n.max(1024) as usize {
        let v = [16777216.0, 1.0, -16777216.0, 0.125, -0.75, 0.1, 1.03125][i % 7];
        mem.write_f32(i * 4, v).expect("x");
        mem.write_f32(131072 + i * 4, (i % 13) as f32 * 0.1 - 0.375)
            .expect("y");
    }
    let mut reference = mem.device.clone();
    run_with_float_mode(
        k,
        Launch {
            block,
            ..Launch::default()
        },
        &params,
        &mut reference,
        &[],
        FloatMode::G13,
    )
    .expect("interpreter");
    let generic = lower_kir_kernel(k, config()).expect("generic");
    let special = specialize_launch(k, config(), &params, block);
    assert_eq!(special.is_some(), bound, "{name} width {n}");
    let mut ops = Vec::new();
    for program in std::iter::once(&generic).chain(special.iter().map(|b| &b.tier1)) {
        let mut trial = mem.clone();
        simulate_binary(&program.binary, [1, 1, 1], block, &mut trial, 65536).expect("simulate");
        assert_eq!(
            trial
                .device
                .iter()
                .zip(&reference)
                .position(|(a, b)| a != b),
            None,
            "{name} width {n}"
        );
        ops = decode_program(&program.binary.code).expect("instructions");
    }
    ops
}

#[test]
fn arithmetic_unroll_keeps_last_iteration_values_and_respects_budget() {
    for n in [1, 17, 128, 129] {
        let src = AIR.replace("icmp eq i32 %19, 128", &format!("icmp eq i32 %19, {n}"));
        let m = kir::air::lower(&src).expect("AIR");
        let ops = check(&m, "fma_serial", 7, 7, false);
        assert_eq!(
            ops.iter().any(|op| matches!(op, AgxInst::Repeat { .. })),
            n > 128
        );
        assert_eq!(
            ops.iter()
                .filter(|op| matches!(op, AgxInst::FFma { .. }))
                .count(),
            if n > 128 { 1 } else { n }
        );
        if n == 128 {
            let ops = check(&m, "fma_four", 7, 7, false);
            assert_eq!(
                ops.iter()
                    .filter(|op| matches!(op, AgxInst::FFma { .. }))
                    .count(),
                128
            );
        }
    }
}

#[test]
fn launch_proof_keeps_zero_trip_and_incomplete_steps_generic() {
    let m = kir::air::lower(AIR).expect("AIR");
    for n in [0, 256, 257, 512, 16384] {
        let ops = check(&m, "row_sum", n, 256, n != 0 && n % 256 == 0);
        let offsets: Vec<_> = ops
            .iter()
            .filter_map(|inst| match inst {
                AgxInst::Warp {
                    op: WarpOp::Xor(n), ..
                } => Some(*n),
                _ => None,
            })
            .collect();
        assert_eq!(offsets, [16, 8, 4, 2, 1, 4, 2, 1]);
        if cfg!(feature = "o3-immediates") && n == 256 {
            assert!(ops.len() < 90);
        }
    }
    for (name, width, threads, bind) in [
        ("gemm", 4, 16, false),
        ("gemm", 8, 64, true),
        ("gemm4", 16, 64, true),
    ] {
        check(&m, name, width, threads, bind);
    }
}

#[test]
fn wide_scales_preserve_carry_and_wrapping() {
    for scale in [2, 4, 5, 1u64 << 31, 1u64 << 32] {
        let src = format!(
            "kir 1
kernel wide 0 0 8
param input i64 0 8
block ^0
  %0:i64 = const 0x0
  %1:ptr.param = address %0
  %2:i64 = load gpu relaxed %1
  %3:i64 = const 0x{scale:x}
  %4:i64 = alu mul false false rne false false %2 %3
  %5:ptr.global = address %0
  = store gpu relaxed %5 %4
  %6:i16 = const 0x0
  ret
end
"
        );
        let m: Module = src.parse().expect("KIR");
        let prog = lower_kir_kernel(&m.kernels[0], config()).expect("compile");
        for x in [0, 0x80000001, 0x12345678ffffffff, u64::MAX] {
            let mut mem = SimMemory::new(0, 8, vec![x as u32, (x >> 32) as u32, 1, 1, 1], 0);
            simulate_binary(&prog.binary, [1; 3], [1; 3], &mut mem, 512).expect("execute");
            assert_eq!(mem.device, x.wrapping_mul(scale).to_le_bytes());
        }
    }
}
