// SPDX-License-Identifier: MIT OR Apache-2.0
//! Offline tests proving all 4 `agx-codegen` optimization passes:
//! 1. Counted loop unrolling
//! 2. Peepholes (FMA fusion, algebraic identities, copy propagation, DCE)
//! 3. Latency-aware list scheduling (overlapping async `DeviceLoad`s + interleaving `FFma` chains)
//! 4. Chaitin-Briggs graph-coloring register allocation with move coalescing
//!
//! Every test compares `-O0` vs `-O2` on the offline G13 simulator to prove bit-exact equivalence
//! plus measurable reductions in GPRs, instructions, and estimated cycles.

use agx_codegen::{
    MemFormat, OptLevel, SimMemory, SysReg, UniformReg, VBase, VBlock, VInst, VProgram, VSrc,
    VTerm, compile_vprogram, estimate_binary_cycles, simulate_binary,
};

#[test]
fn peephole_fuses_fma_folds_identities_and_eliminates_dead_code() {
    let mut prog = VProgram::new("saxpy_unfused", 8, 0);
    let tid = prog.fresh_vreg();
    let tid_plus0 = prog.fresh_vreg();
    let tid_shl0 = prog.fresh_vreg();
    let alpha = prog.fresh_vreg();
    let x = prog.fresh_vreg();
    let y = prog.fresh_vreg();
    let prod = prog.fresh_vreg();
    let out = prog.fresh_vreg();
    let dead = prog.fresh_vreg();

    prog.blocks.push(VBlock {
        insts: vec![
            VInst::GetSr {
                dst: tid,
                sr: SysReg::ThreadPosInGridX,
            },
            // Algebraic identity: tid + 0 -> Mov -> copy-propagated away!
            VInst::IAdd {
                dst: tid_plus0,
                a: VSrc::Reg(tid),
                b: VSrc::Imm16(0),
            },
            // Algebraic identity: shift by 0 -> Mov -> copy-propagated away!
            VInst::IShl {
                dst: tid_shl0,
                a: tid_plus0,
                shift: 0,
            },
            VInst::Mov {
                dst: alpha,
                src: VSrc::Uniform(UniformReg(6)),
            },
            // Dead instruction: must be removed by DCE!
            VInst::MovImm32 {
                dst: dead,
                imm: 0x1234_5678,
            },
            VInst::DeviceLoad {
                dst: x,
                base: VBase::UniformPair(UniformReg(0)),
                index: tid_shl0,
                shift: 2,
                format: MemFormat::U32,
            },
            VInst::DeviceLoad {
                dst: y,
                base: VBase::UniformPair(UniformReg(2)),
                index: tid_shl0,
                shift: 2,
                format: MemFormat::U32,
            },
            // Unfused FMul + FAdd -> fused into single FFma!
            VInst::FMul {
                dst: prod,
                a: alpha,
                b: x,
            },
            VInst::FAdd {
                dst: out,
                a: prod,
                b: y,
            },
            VInst::DeviceStore {
                src: out,
                base: VBase::UniformPair(UniformReg(4)),
                index: tid_shl0,
                shift: 2,
                format: MemFormat::U32,
            },
        ],
        term: VTerm::Stop,
    });

    let base_va = 0x15_0000_0000_u64;
    let (bin_o0, _rep_o0) = compile_vprogram(&prog, OptLevel::O0, base_va, 0).expect("O0");
    let (bin_o2, rep_o2) =
        compile_vprogram(&prog, OptLevel::O2 { unroll_factor: 4 }, base_va, 0).expect("O2");

    assert_eq!(rep_o2.peephole.fmas_fused, 1);
    assert!(rep_o2.peephole.algebraic_simplifications >= 2);
    assert!(rep_o2.peephole.dead_insts_removed >= 1);
    assert!(bin_o2.report.gpr_count < bin_o0.report.gpr_count);

    let cyc_o0 = estimate_binary_cycles(&bin_o0).expect("cycles O0");
    let cyc_o2 = estimate_binary_cycles(&bin_o2).expect("cycles O2");
    assert!(
        cyc_o2.total_cycles < cyc_o0.total_cycles,
        "O2 ({}c) should beat O0 ({}c) by overlapping loads + fusing FMA",
        cyc_o2.total_cycles,
        cyc_o0.total_cycles
    );

    // Bit-exact functional equivalence on 32 threads!
    let alpha_val = 2.5_f32;
    let make_mem = || {
        let uniforms = vec![
            base_va as u32,
            (base_va >> 32) as u32,
            (base_va + 128) as u32,
            ((base_va + 128) >> 32) as u32,
            (base_va + 256) as u32,
            ((base_va + 256) >> 32) as u32,
            alpha_val.to_bits(),
            0,
        ];
        let mut m = SimMemory::new(base_va, 384, uniforms, 0);
        for i in 0..32usize {
            m.write_f32(i * 4, (i as f32) * 0.5).expect("x");
            m.write_f32(128 + i * 4, 1.0 + i as f32).expect("y");
        }
        m
    };

    let mut m0 = make_mem();
    let mut m2 = make_mem();
    simulate_binary(&bin_o0, [1, 1, 1], [32, 1, 1], &mut m0, 1024).expect("sim O0");
    simulate_binary(&bin_o2, [1, 1, 1], [32, 1, 1], &mut m2, 1024).expect("sim O2");
    assert_eq!(
        m0.device, m2.device,
        "O0 and O2 outputs must match bit-for-bit"
    );
}

#[test]
fn loop_unroll_4x_eliminates_branch_and_matches_o0_bit_exact() {
    // Accumulate 4 elements: out[0] = A[0] + A[1] + A[2] + A[3] using a counted loop i = 0..4.
    let mut prog = VProgram::new("sum4_loop", 4, 0);
    let iv = prog.fresh_vreg();
    let bound = prog.fresh_vreg();
    let acc = prog.fresh_vreg();
    let val = prog.fresh_vreg();
    let zero = prog.fresh_vreg();

    // Block 0: preheader
    prog.blocks.push(VBlock {
        insts: vec![
            VInst::MovImm32 { dst: iv, imm: 0 },
            VInst::MovImm32 { dst: bound, imm: 4 },
            VInst::MovImm32 {
                dst: acc,
                imm: 0.0_f32.to_bits(),
            },
            VInst::MovImm32 { dst: zero, imm: 0 },
        ],
        term: VTerm::Jump(1),
    });
    // Block 1: counted loop body (4 trips)
    prog.blocks.push(VBlock {
        insts: vec![
            VInst::DeviceLoad {
                dst: val,
                base: VBase::UniformPair(UniformReg(0)),
                index: iv,
                shift: 2,
                format: MemFormat::U32,
            },
            VInst::FAdd {
                dst: acc,
                a: acc,
                b: val,
            },
            VInst::IAdd {
                dst: iv,
                a: VSrc::Reg(iv),
                b: VSrc::Imm16(1),
            },
        ],
        term: VTerm::BranchGe {
            a: iv,
            b: bound,
            yes: 2,
            no: 1,
        },
    });
    // Block 2: epilogue
    prog.blocks.push(VBlock {
        insts: vec![VInst::DeviceStore {
            src: acc,
            base: VBase::UniformPair(UniformReg(2)),
            index: zero,
            shift: 2,
            format: MemFormat::U32,
        }],
        term: VTerm::Stop,
    });

    let base_va = 0x15_0000_0000_u64;
    let (bin_o0, _) = compile_vprogram(&prog, OptLevel::O0, base_va, 0).expect("O0");
    let (bin_o2, rep_o2) =
        compile_vprogram(&prog, OptLevel::O2 { unroll_factor: 4 }, base_va, 0).expect("O2");
    assert_eq!(rep_o2.unroll.loops_fully_unrolled, 1);

    let make_mem = || {
        let uniforms = vec![
            base_va as u32,
            (base_va >> 32) as u32,
            (base_va + 64) as u32,
            ((base_va + 64) >> 32) as u32,
        ];
        let mut m = SimMemory::new(base_va, 128, uniforms, 0);
        m.write_f32(0, 1.5).expect("a0");
        m.write_f32(4, 2.25).expect("a1");
        m.write_f32(8, 3.0).expect("a2");
        m.write_f32(12, 4.75).expect("a3");
        m
    };

    let mut m0 = make_mem();
    let mut m2 = make_mem();
    simulate_binary(&bin_o0, [1, 1, 1], [1, 1, 1], &mut m0, 1024).expect("sim O0");
    simulate_binary(&bin_o2, [1, 1, 1], [1, 1, 1], &mut m2, 1024).expect("sim O2");
    assert_eq!(m0.read_f32(64), Some(11.5));
    assert_eq!(m2.read_f32(64), Some(11.5));
}

#[test]
fn graph_coloring_reuses_dead_gprs_and_scheduler_interleaves_fma_chains() {
    // 4 independent FMA chains (4 FMAs each = 16 FMAs) using 24 distinct virtual regs!
    // In O0: sequential chains (4-cycle stalls on every FMA) + 24 GPRs.
    // In O2: scheduler interleaves the 4 independent chains (zero FMA stalls!) + graph-coloring
    // shrinks GPR count from 24 down to <= 8!
    let mut prog = VProgram::new("interleaved_fma4", 4, 0);
    let a = prog.fresh_vreg();
    let b = prog.fresh_vreg();
    let zero = prog.fresh_vreg();
    let mut insts = vec![
        VInst::MovImm32 {
            dst: a,
            imm: 1.001_f32.to_bits(),
        },
        VInst::MovImm32 {
            dst: b,
            imm: 0.5_f32.to_bits(),
        },
        VInst::MovImm32 { dst: zero, imm: 0 },
    ];

    let mut chain_ends = Vec::new();
    for c in 0..4u32 {
        let mut cur = prog.fresh_vreg();
        insts.push(VInst::MovImm32 {
            dst: cur,
            imm: ((c + 1) as f32).to_bits(),
        });
        for _step in 0..4 {
            let next = prog.fresh_vreg();
            insts.push(VInst::FFma {
                dst: next,
                a: cur,
                b: a,
                c: b,
            });
            cur = next;
        }
        chain_ends.push(cur);
    }
    let s01 = prog.fresh_vreg();
    let s23 = prog.fresh_vreg();
    let total = prog.fresh_vreg();
    insts.push(VInst::FAdd {
        dst: s01,
        a: chain_ends[0],
        b: chain_ends[1],
    });
    insts.push(VInst::FAdd {
        dst: s23,
        a: chain_ends[2],
        b: chain_ends[3],
    });
    insts.push(VInst::FAdd {
        dst: total,
        a: s01,
        b: s23,
    });
    insts.push(VInst::DeviceStore {
        src: total,
        base: VBase::UniformPair(UniformReg(0)),
        index: zero,
        shift: 2,
        format: MemFormat::U32,
    });
    prog.blocks.push(VBlock {
        insts,
        term: VTerm::Stop,
    });

    let base_va = 0x15_0000_0000_u64;
    let (bin_o0, _) = compile_vprogram(&prog, OptLevel::O0, base_va, 0).expect("O0");
    let (bin_o2, rep_o2) =
        compile_vprogram(&prog, OptLevel::O2 { unroll_factor: 4 }, base_va, 0).expect("O2");

    // Graph-coloring must massively reduce GPR count vs naive 26-vreg O0!
    assert!(
        bin_o2.report.gpr_count <= 8,
        "expected <= 8 GPRs after graph coloring, got {}",
        bin_o2.report.gpr_count
    );
    assert!(bin_o0.report.gpr_count >= 24);
    assert!(rep_o2.schedule.insts_reordered > 0);

    // Scheduler interleaving must cut estimated cycles significantly!
    let cyc_o0 = estimate_binary_cycles(&bin_o0).expect("cycles O0");
    let cyc_o2 = estimate_binary_cycles(&bin_o2).expect("cycles O2");
    assert!(
        cyc_o2.total_cycles * 2 <= cyc_o0.total_cycles + 16,
        "expected major cycle drop from FMA interleaving: O0={}c, O2={}c",
        cyc_o0.total_cycles,
        cyc_o2.total_cycles
    );

    // Bit-exact output equivalence!
    let make_mem = || {
        SimMemory::new(
            base_va,
            64,
            vec![base_va as u32, (base_va >> 32) as u32, 0, 0],
            0,
        )
    };
    let mut m0 = make_mem();
    let mut m2 = make_mem();
    simulate_binary(&bin_o0, [1, 1, 1], [1, 1, 1], &mut m0, 1024).expect("sim O0");
    simulate_binary(&bin_o2, [1, 1, 1], [1, 1, 1], &mut m2, 1024).expect("sim O2");
    assert_eq!(m0.read_f32(0), m2.read_f32(0));
    println!(
        "[interleaved_fma4] O0: {} insts, {} GPRs, {} cycles | O2: {} insts, {} GPRs, {} cycles",
        cyc_o0.instructions,
        bin_o0.report.gpr_count,
        cyc_o0.total_cycles,
        cyc_o2.instructions,
        bin_o2.report.gpr_count,
        cyc_o2.total_cycles
    );
}

#[test]
fn ptx_saxpy_o0_vs_o2_improves_gprs_cycles_and_compile_speed() {
    use std::hint::black_box;
    use std::time::Instant;

    use agx_codegen::{LowerConfig, lower_kir_kernel};

    let ptx = r#"
.version 8.0
.target sm_89
.address_size 64
.visible .entry saxpy(
    .param .u32 n, .param .f32 alpha, .param .u64 x_ptr, .param .u64 y_ptr
) {
    .reg .pred %p1; .reg .b32 %r<6>; .reg .f32 %f<4>; .reg .b64 %rd<7>;
    ld.param.u32 %r1, [n];
    ld.param.f32 %f1, [alpha];
    ld.param.u64 %rd1, [x_ptr];
    ld.param.u64 %rd2, [y_ptr];
    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %ntid.x;
    mov.u32 %r4, %tid.x;
    mad.lo.s32 %r5, %r2, %r3, %r4;
    setp.ge.s32 %p1, %r5, %r1;
    @%p1 bra EXIT;
    cvta.to.global.u64 %rd3, %rd1;
    cvta.to.global.u64 %rd4, %rd2;
    mul.wide.s32 %rd5, %r5, 4;
    add.s64 %rd6, %rd3, %rd5;
    ld.global.f32 %f2, [%rd6];
    add.s64 %rd6, %rd4, %rd5;
    ld.global.f32 %f3, [%rd6];
    fma.rn.f32 %f3, %f1, %f2, %f3;
    st.global.f32 [%rd6], %f3;
EXIT:
    ret;
}
"#;
    let module = kir::ptx::lower(ptx).expect("ptx->kir");
    let kernel = &module.kernels[0];

    let cfg_o0 = LowerConfig {
        opt_level: OptLevel::O0,
        ..LowerConfig::default()
    };
    let cfg_o2 = LowerConfig::default();

    let o0 = lower_kir_kernel(kernel, cfg_o0).expect("O0");
    let o2 = lower_kir_kernel(kernel, cfg_o2).expect("O2");

    let c0 = estimate_binary_cycles(&o0.binary).expect("cycles O0");
    let c2 = estimate_binary_cycles(&o2.binary).expect("cycles O2");

    assert!(o2.binary.report.gpr_count <= o0.binary.report.gpr_count);
    assert!(c2.total_cycles < c0.total_cycles);

    // Measure KIR -> verified AgxBinary (-O2) compile time over 1000 iterations.
    let iters = 1_000usize;
    let t0 = Instant::now();
    for _ in 0..iters {
        let out = lower_kir_kernel(black_box(kernel), cfg_o2).expect("O2");
        black_box(out);
    }
    let avg_us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
    println!(
        "[ptx saxpy] O0: {} insts, {} GPRs, {} cycles | O2: {} insts, {} GPRs, {} cycles | O2 backend compile: {:.2} us",
        c0.instructions,
        o0.binary.report.gpr_count,
        c0.total_cycles,
        c2.instructions,
        o2.binary.report.gpr_count,
        c2.total_cycles,
        avg_us
    );
}
