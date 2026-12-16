// SPDX-License-Identifier: MIT OR Apache-2.0
use agx_codegen::{
    FpPolicy, LowerConfig, OptLevel, ScoreboardPolicy, SimMemory, lower_kir_kernel, simulate_binary,
};

// The unused high bits of the offset must survive the 32-to-64-bit widening.
// Also exercise the shuffle bounds predicate separately from source membership.
const PTX: &str = r#"
.version 8.0
.target sm_80
.address_size 64
.visible .entry sample(.param .u64 dst) {
    .reg .b64 %base, %offset, %addr;
    .reg .b32 %id, %value, %out;
    .reg .pred %valid;
    ld.param.u64 %base, [dst];
    mov.u32 %id, %tid.x;
    mul.wide.u32 %offset, %id, 4;
    add.s64 %addr, %base, %offset;
    shfl.sync.bfly.b32 %value|%valid, %id, 4, 31, 0xffffffff;
    selp.u32 %out, %value, 999, %valid;
    st.global.u32 [%addr], %out;
    ret;
}
"#;

fn simulate(ptx: &str, threads: u32, base: u64, origin: u64, o3: bool) -> (Vec<u32>, usize) {
    let module = kir::ptx::lower(ptx).expect("PTX");
    let mut config = LowerConfig::default();
    if o3 {
        config.opt_level = OptLevel::O3 {
            fp_policy: FpPolicy::Strict,
            schedule: None,
            scoreboard: ScoreboardPolicy::RoundRobin,
        };
    }
    let lowered = lower_kir_kernel(&module.kernels[0], config).expect("lower");
    let uniforms = vec![base as u32, (base >> 32) as u32, threads, 1, 1];
    let mut mem = SimMemory::new(origin, 4 * threads as usize, uniforms, 0);
    simulate_binary(&lowered.binary, [1, 1, 1], [threads, 1, 1], &mut mem, 4096).expect("simulate");
    let output = (0..threads as usize)
        .map(|i| mem.read_u32(4 * i).expect("word"))
        .collect();
    (output, lowered.binary.code.len())
}

#[test]
fn butterfly_preserves_absent_sources_and_clamped_predicates() {
    for threads in [5, 19, 32, 35] {
        let expected: Vec<_> = (0..threads)
            .map(|i| if i ^ 4 < threads { i ^ 4 } else { i })
            .collect();
        let base = 0x15_ffff_fff8;
        let (values, size) = simulate(PTX, threads, base, base, true);
        assert_eq!(values, expected);
        let (old, old_size) = simulate(PTX, threads, base, base, false);
        assert_eq!(old, expected);
        if cfg!(feature = "o3-indexed") || cfg!(feature = "o3-butterfly") {
            assert!(size < old_size);
        }
    }
    let clamped = PTX.replace(", 4, 31,", ", 4, 3,");
    assert_eq!(
        simulate(&clamped, 8, 0, 0, true).0,
        [999, 999, 999, 999, 0, 1, 2, 3]
    );
    // Both groups execute the same exchange. Each XOR source is active
    // but excluded from the caller's group, so all lanes keep their value.
    let disjoint = PTX
        .replace(
            "shfl.sync",
            "setp.lt.u32 %valid, %id, 4; selp.u32 %out, 15, 240, %valid; shfl.sync",
        )
        .replace("0xffffffff", "%out");
    assert_eq!(
        simulate(&disjoint, 8, 0, 0, true).0,
        [0, 1, 2, 3, 4, 5, 6, 7]
    );
}

#[test]
fn indexed_word_keeps_the_high_product_bits_and_negative_offsets() {
    let high = PTX.replace(
        "mul.wide.u32 %offset, %id",
        "add.u32 %value, %id, 0x80000000;\n    mul.wide.u32 %offset, %value",
    );
    let negative = high.replace("mul.wide.u32", "mul.wide.s32");
    let base = 0x15_0000_0000;
    for (ptx, origin) in [(&high, base + (1 << 33)), (&negative, base - (1 << 33))] {
        assert_eq!(
            simulate(ptx, 8, base, origin, true).0,
            [4, 5, 6, 7, 0, 1, 2, 3]
        );
    }
}

#[test]
fn shared_address_survives_a_load_and_store() {
    let shared = PTX.replace(
        "st.global.u32",
        "ld.global.u32 %value, [%addr]; add.u32 %out, %out, %value; st.global.u32",
    );
    let base = 0x15_ffff_fff8;
    assert_eq!(
        simulate(&shared, 8, base, base, true).0,
        [4, 5, 6, 7, 0, 1, 2, 3]
    );
}

#[cfg(feature = "o3-stream")]
mod streams {
    use agx_codegen::{
        AgxInst, FpPolicy, LowerConfig, OptLevel, ScoreboardPolicy, SimMemory, decode_program,
        lower_kir::specialize_launch, lower_kir_kernel, simulate_binary,
    };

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

    fn params(n: u32) -> Vec<u8> {
        [0u32, 0, 65536, 0, 131072, 0, n]
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect()
    }

    #[test]
    fn loop_versions_preserve_tail_bounds_and_sum_order() {
        let module = kir::ptx::lower(include_str!(
            "../../../benchmarks/cuda/workloads/scaling.ptx"
        ))
        .expect("PTX");
        let k = module.kernel("row_sum").expect("sum");
        let generic = lower_kir_kernel(k, config()).expect("generic");
        let ops = decode_program(&generic.binary.code).expect("decode");
        assert_eq!(
            ops.iter()
                .filter(|op| matches!(op, AgxInst::Repeat { .. }))
                .count(),
            2
        );
        for n in [0, 256, 512, 7 * 256, 8 * 256, 9 * 256, 16 * 256] {
            let inputs: Vec<_> = (0..n)
                .map(|i| [16777216.0f32, 1.0, -16777216.0, 0.5][(i / 256 % 4) as usize])
                .collect();
            let lane = inputs.iter().step_by(256).fold(0.0f32, |a, b| a + b);
            let mut mem =
                SimMemory::new(0, 131076, vec![0, 0, 65536, 0, 131072, 0, n, 256, 1, 1], 32);
            for (i, &v) in inputs.iter().enumerate() {
                mem.write_f32(4 * i, v).expect("input");
            }
            mem.write_u32(131072, 0xdeadbeef).expect("poison");
            let bound = specialize_launch(k, config(), &params(n), [256, 1, 1]);
            assert_eq!(
                bound.is_some(),
                n == 256 || (cfg!(feature = "o3-pipeline") && n > 256)
            );
            for program in std::iter::once(&generic).chain(bound.iter().map(|b| &b.tier1)) {
                let mut trial = mem.clone();
                simulate_binary(&program.binary, [1, 1, 1], [256, 1, 1], &mut trial, 8192)
                    .expect("execute");
                assert_eq!(trial.read_f32(131072), Some(lane * 256.0));
                assert_eq!(&trial.device[..131072], &mem.device[..131072]);
            }
        }
        assert!(specialize_launch(k, config(), &params(256), [31, 1, 1]).is_none());
        assert!(specialize_launch(k, config(), &params(u32::MAX), [256, 1, 1]).is_none());
        assert!(specialize_launch(k, config(), &[], [256, 1, 1]).is_none());
    }

    #[cfg(feature = "o3-uniform")]
    #[test]
    fn uniform_loop_requires_whole_iterations_and_drains_both_slots() {
        let module = kir::ptx::lower(include_str!(
            "../../../benchmarks/cuda/workloads/blocked.ptx"
        ))
        .expect("PTX");
        let k = module.kernel("gemm4").expect("matrix");
        let block = [256, 1, 1];
        for n in [0, 129, u32::MAX] {
            assert!(
                specialize_launch(k, config(), &params(n), block).is_none(),
                "n={n}"
            );
        }
        // Full expansion can handle a final short group, while the
        // versioned two-iteration loop needs an even trip count.
        for n in [3, 31] {
            assert_eq!(
                specialize_launch(k, config(), &params(n), block).is_some(),
                cfg!(feature = "o3-pipeline") && !cfg!(feature = "o3-compact")
            );
        }
        let once = specialize_launch(k, config(), &params(1), block).expect("one iteration");
        assert!(
            !decode_program(&once.tier1.binary.code)
                .expect("decode")
                .iter()
                .any(|op| matches!(op, AgxInst::Repeat { .. }))
        );
        let bound = specialize_launch(k, config(), &params(32), block).expect("bound");
        let ops = decode_program(&bound.tier1.binary.code).expect("decode");
        let mut counts = [0; 2];
        let mut max = [0; 2];
        for op in ops {
            match op {
                AgxInst::DeviceLoad { scoreboard, .. } => {
                    let s = scoreboard as usize;
                    counts[s] += 1;
                    max[s] = max[s].max(counts[s]);
                }
                AgxInst::Wait { slot } => counts[slot as usize] = 0,
                AgxInst::Repeat { .. } | AgxInst::Stop => assert_eq!(counts, [0, 0]),
                _ => {}
            }
        }
        if cfg!(feature = "o3-strip") {
            assert_eq!(max, [8, 8]);
        } else if cfg!(feature = "o3-pipeline") && !cfg!(feature = "o3-compact") {
            assert!(max.iter().all(|n| (1..=8).contains(n)));
        } else {
            assert_eq!(max, [8, 2]);
        }
        let mut mem = SimMemory::new(
            0,
            131072 + 4096,
            vec![0, 0, 65536, 0, 131072, 0, 32, 256, 1, 1],
            0,
        );
        for i in 0..1024 {
            mem.write_f32(i * 4, (i % 7) as f32).expect("input");
            mem.write_f32(65536 + i * 4, f32::from(i % 33 == 0))
                .expect("identity");
        }
        simulate_binary(&bound.tier1.binary, [1, 1, 1], block, &mut mem, 8192).expect("execute");
        assert_eq!(mem.device[..4096], mem.device[131072..]);
    }

    #[cfg(feature = "o3-tile")]
    #[test]
    fn tile_broadcasts_require_whole_warps_and_an_exact_trip_count() {
        use agx_codegen::isa::WarpOp;
        let m: kir::ir::Module = include_str!("../../../benchmarks/cuda/workloads/tile.kir")
            .parse()
            .expect("tile KIR");
        for (name, rows) in [("gemm", 1), ("gemm4", 4)] {
            let k = m.kernel(name).expect("matrix");
            let compile = |n, width| specialize_launch(k, config(), &params(n), [width, 1, 1]);
            assert!(compile(64, 31).is_none());
            assert!(compile(33, 256).is_none());
            for n in [32, 64] {
                let result = compile(n, 256).expect("whole tiles");
                let ops = decode_program(&result.tier1.binary.code).expect("decode");
                let broadcasts = ops
                    .iter()
                    .filter(|op| {
                        matches!(
                            op,
                            AgxInst::Warp {
                                op: WarpOp::Broadcast(_),
                                ..
                            }
                        )
                    })
                    .count();
                assert_eq!(broadcasts, 32 * rows);
                let loops = ops
                    .iter()
                    .filter(|op| matches!(op, AgxInst::Repeat { .. }))
                    .count();
                assert_eq!(loops, usize::from(n > 32 || !cfg!(feature = "o3-pair")));
            }
        }
    }

    #[cfg(feature = "o3-pair")]
    #[test]
    fn silicon_pair_uses_two_word_components_and_an_even_register() {
        use agx_codegen::{BaseAddr, MemFormat, Reg, UniformReg, hw_g13::encode_silicon_g13};
        let encode = |dst| {
            encode_silicon_g13(&[
                AgxInst::DeviceLoad {
                    dst,
                    base: BaseAddr::UniformPair(UniformReg(0)),
                    index: Reg::r32(0),
                    shift: 2,
                    format: MemFormat::U64,
                    scoreboard: 0,
                },
                AgxInst::Wait { slot: 0 },
                AgxInst::Stop,
            ])
        };
        assert!(encode(Reg::r32(2)).is_err());
        assert!(encode(Reg::r64(3)).is_err());
        let (bytes, _) = encode(Reg::r64(2)).expect("aligned pair");
        let word = u64::from_le_bytes(bytes[..8].try_into().expect("load"));
        assert_eq!((word >> 7) & 7, MemFormat::U32 as u64);
        assert_eq!((word >> 52) & 15, 3);
    }

    #[cfg(feature = "o3-pair")]
    #[test]
    fn paired_loads_drain_both_words_and_preserve_lane_order() {
        let m: kir::ir::Module = include_str!("../../../benchmarks/cuda/workloads/pairs.kir")
            .parse()
            .expect("paired reduction");
        let k = m.kernel("row_sum").expect("sum");
        let block = [256, 1, 1];
        let n = 16384;
        let result = specialize_launch(k, config(), &params(n), block).expect("bound");
        let mut pending = [0; 2];
        let mut pairs = 0;
        for op in decode_program(&result.tier1.binary.code).expect("decode") {
            match op {
                AgxInst::DeviceLoad {
                    dst,
                    base,
                    format,
                    scoreboard,
                    ..
                } => {
                    assert_eq!(format, agx_codegen::MemFormat::U64);
                    assert_eq!(dst.size, agx_codegen::RegSize::Bits64);
                    assert!(dst.index.is_multiple_of(2));
                    assert_eq!(
                        base,
                        agx_codegen::BaseAddr::UniformPair(agx_codegen::UniformReg(0))
                    );
                    pairs += 1;
                    pending[scoreboard as usize] += 1;
                    assert!(pending.iter().all(|count| *count <= 8));
                }
                AgxInst::Wait { slot } => pending[slot as usize] = 0,
                AgxInst::ThreadgroupBarrier | AgxInst::Stop => assert_eq!(pending, [0, 0]),
                _ => {}
            }
        }
        assert_eq!(pairs, 32);
        let mut mem = SimMemory::new(0, 131080, vec![0, 0, 65536, 0, 131072, 0, n, 256, 1, 1], 32);
        let mut lanes = [0.0f32; 256];
        for i in 0..n as usize {
            let value = [16777216.0f32, 1.0, -16777216.0, (i % 2 + 1) as f32][i / 256 % 4];
            lanes[i % 256] += value;
            mem.write_f32(4 * i, value).expect("input");
        }
        mem.write_u32(131076, 0xdeadbeef).expect("guard");
        let before = mem.device.clone();
        simulate_binary(&result.tier1.binary, [1, 1, 1], block, &mut mem, 8192).expect("execute");
        assert_eq!(mem.read_f32(131072), Some(lanes.iter().sum()));
        assert_eq!(mem.device[..131072], before[..131072]);
        assert_eq!(mem.device[131076..], before[131076..]);
    }

    #[cfg(feature = "o3-compact")]
    #[test]
    fn full_expansion_has_a_trip_limit_and_uses_relocatable_uniform_bases() {
        let m: kir::ir::Module = include_str!("../../../benchmarks/cuda/workloads/scaling.kir")
            .parse()
            .expect("verified KIR");
        let sum = m.kernel("row_sum").expect("sum");
        let block = [256, 1, 1];
        for n in [257, 129 * 256, 1 << 30] {
            assert!(specialize_launch(sum, config(), &params(n), block).is_none());
        }
        let result = specialize_launch(sum, config(), &params(128 * 256), block).expect("bounded");
        let ops = decode_program(&result.tier1.binary.code).expect("decode");
        let mut loads = 0;
        let mut pending = [0; 2];
        let mut overlap = false;
        assert!(!ops.iter().any(|op| matches!(op, AgxInst::Repeat { .. })));
        for inst in ops {
            match inst {
                AgxInst::DeviceLoad {
                    base, scoreboard, ..
                } => {
                    assert_eq!(
                        base,
                        agx_codegen::BaseAddr::UniformPair(agx_codegen::UniformReg(0))
                    );
                    loads += 1;
                    pending[scoreboard as usize] += 1;
                    assert!(pending.iter().all(|n| *n <= 8));
                }
                AgxInst::Wait { slot } => pending[slot as usize] = 0,
                AgxInst::FAdd { .. } => overlap |= pending != [0, 0],
                AgxInst::ThreadgroupBarrier | AgxInst::Stop => assert_eq!(pending, [0, 0]),
                _ => {}
            }
        }
        assert_eq!(loads, 128);
        assert!(overlap);
    }
}
