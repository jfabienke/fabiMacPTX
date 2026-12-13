// SPDX-License-Identifier: MIT OR Apache-2.0
//! Offline codegen tests: 100% bijective G13 encode/decode round-trip, static hazard verifier
//! rejection proofs, 23-byte USC descriptor round-trip, and reference kernels (`write_magic`,
//! `fill_u32`, `vector_add_f32`).

use agx_codegen::kernels::{build_fill_u32, build_vector_add_f32, build_write_magic};
use agx_codegen::{
    AgxInst, BarrierScope, BaseAddr, CodecError, MemFormat, Reg, Src, SysReg, UniformReg,
    UscDescriptor, UscError, VerifyError, VerifyLimits, decode_program, encode_program,
    verify_program,
};

#[test]
fn all_tier1_opcodes_round_trip_bijectively() {
    let program = vec![
        AgxInst::Nop,
        AgxInst::MovImm32 {
            dst: Reg::r32(0),
            imm: 0xdead_beef,
        },
        AgxInst::GetSr {
            dst: Reg::r32(1),
            sr: SysReg::ThreadPosInGridX,
        },
        AgxInst::GetSr {
            dst: Reg::r32(2),
            sr: SysReg::ThreadIndexInSimdgroup,
        },
        AgxInst::IAdd {
            dst: Reg::r32(3),
            a: Src::Reg(Reg::r32(1)),
            b: Src::Imm16(0x1234),
        },
        AgxInst::IAdd {
            dst: Reg::r32(4),
            a: Src::Uniform(UniformReg(2)),
            b: Src::Reg(Reg::r32(3)),
        },
        AgxInst::IMad {
            dst: Reg::r32(5),
            a: Reg::r32(1),
            b: Reg::r32(2),
            c: Reg::r32(3),
        },
        AgxInst::FAdd {
            dst: Reg::r32(6),
            a: Reg::r32(1),
            b: Reg::r32(2),
        },
        AgxInst::FMul {
            dst: Reg::r32(7),
            a: Reg::r32(6),
            b: Reg::r32(1),
        },
        AgxInst::FFma {
            dst: Reg::r32(8),
            a: Reg::r32(6),
            b: Reg::r32(7),
            c: Reg::r32(0),
        },
        AgxInst::DeviceLoad {
            dst: Reg::r32(9),
            base: BaseAddr::UniformPair(UniformReg(0)),
            index: Reg::r32(1),
            shift: 2,
            format: MemFormat::U32,
            scoreboard: 0,
        },
        AgxInst::Wait { slot: 0 },
        AgxInst::LocalStore {
            src: Reg::r32(9),
            offset: Reg::r32(2),
            format: MemFormat::U32,
        },
        AgxInst::ThreadgroupBarrier,
        AgxInst::LocalLoad {
            dst: Reg::r32(10),
            offset: Reg::r32(2),
            format: MemFormat::U32,
        },
        AgxInst::MemoryBarrier {
            scope: BarrierScope::Device,
        },
        AgxInst::DeviceStore {
            src: Reg::r32(10),
            base: BaseAddr::RegPair(12),
            index: Reg::r32(1),
            shift: 2,
            format: MemFormat::U32,
            scoreboard: 3,
        },
        AgxInst::Wait { slot: 3 },
        AgxInst::JmpExecAny { rel_bytes: 6 },
        AgxInst::JmpExecNone { rel_bytes: 6 },
        AgxInst::Stop,
    ];

    let bytes = encode_program(&program).expect("encode all tier-1 opcodes");
    assert_eq!(
        bytes.len() % 2,
        0,
        "AGX instruction stream must be 16-bit aligned"
    );
    let decoded = decode_program(&bytes).expect("decode all tier-1 opcodes");
    assert_eq!(decoded, program, "100% bijective round-trip mismatch");

    let report = verify_program(
        &decoded,
        VerifyLimits {
            uniform_regs: 8,
            shared_memory_bytes: 1024,
        },
    )
    .expect("valid program must pass static verifier");
    assert_eq!(report.instruction_count, program.len());
    assert_eq!(report.code_bytes, bytes.len());
    assert!(report.uses_shared_memory);
}

#[test]
fn static_verifier_rejects_unwaited_async_load_hazard() {
    let bad = [
        AgxInst::GetSr {
            dst: Reg::r32(0),
            sr: SysReg::ThreadPosInGridX,
        },
        AgxInst::DeviceLoad {
            dst: Reg::r32(1),
            base: BaseAddr::UniformPair(UniformReg(0)),
            index: Reg::r32(0),
            shift: 2,
            format: MemFormat::U32,
            scoreboard: 2,
        },
        // BUG: reads r1 without `Wait { slot: 2 }`!
        AgxInst::FAdd {
            dst: Reg::r32(2),
            a: Reg::r32(1),
            b: Reg::r32(0),
        },
        AgxInst::Stop,
    ];
    let err = verify_program(&bad, VerifyLimits::default()).expect_err("must reject RAW hazard");
    assert_eq!(
        err,
        VerifyError::UnwaitedLoadHazard {
            pc: 12,
            reg: 1,
            pending_slot: 2,
        }
    );
}

#[test]
fn static_verifier_rejects_unwaited_store_at_stop() {
    let bad = [
        AgxInst::MovImm32 {
            dst: Reg::r32(0),
            imm: 42,
        },
        AgxInst::DeviceStore {
            src: Reg::r32(0),
            base: BaseAddr::UniformPair(UniformReg(0)),
            index: Reg::r32(0),
            shift: 2,
            format: MemFormat::U32,
            scoreboard: 1,
        },
        AgxInst::Stop,
    ];
    let err = verify_program(&bad, VerifyLimits::default()).expect_err("must reject pending store");
    assert_eq!(
        err,
        VerifyError::PendingMemoryAtStop {
            pc: 16,
            pending_mask: 1 << 1,
        }
    );
}

#[test]
fn static_verifier_rejects_missing_stop_and_bad_branch_and_undeclared_shared() {
    assert_eq!(
        verify_program(&[AgxInst::Nop], VerifyLimits::default()),
        Err(VerifyError::MissingStopTerminator)
    );
    assert_eq!(
        verify_program(
            &[AgxInst::JmpExecAny { rel_bytes: 100 }, AgxInst::Stop],
            VerifyLimits::default()
        ),
        Err(VerifyError::InvalidBranchTarget { pc: 0, target: 100 })
    );
    assert_eq!(
        verify_program(
            &[
                AgxInst::LocalLoad {
                    dst: Reg::r32(0),
                    offset: Reg::r32(0),
                    format: MemFormat::U32,
                },
                AgxInst::Stop,
            ],
            VerifyLimits {
                uniform_regs: 4,
                shared_memory_bytes: 0,
            }
        ),
        Err(VerifyError::SharedMemoryNotDeclared { pc: 0 })
    );
}

#[test]
fn codec_rejects_invalid_registers_and_truncated_bytes() {
    assert_eq!(
        encode_program(&[AgxInst::MovImm32 {
            dst: Reg::r32(200),
            imm: 0,
        }]),
        Err(CodecError::RegisterOutOfRange(200))
    );
    assert_eq!(
        encode_program(&[AgxInst::MovImm32 {
            dst: Reg::r64(3),
            imm: 0,
        }]),
        Err(CodecError::MisalignedRegisterPair(3))
    );
    assert!(matches!(
        decode_program(&[0x62, 0x00, 0x01]),
        Err(CodecError::TruncatedInstruction {
            offset: 0,
            needed: 8
        })
    ));
}

#[test]
fn usc_descriptor_23_byte_round_trip_and_validation() {
    let desc = UscDescriptor {
        uniform_gpu_va: 0x15_0004_2500,
        uniform_start_half: 0,
        uniform_half_regs: 4,
        shared_bytes: 2048,
        shader_pc_offset: 0x1000,
        register_count: 8,
    };
    let wire = desc.encode().expect("encode USC descriptor");
    assert_eq!(wire[0], 0x1d);
    assert_eq!(wire[8], 0x4d);
    assert_eq!(wire[12], 0x0d);
    assert_eq!(wire[13], 0x0c);
    assert_eq!(wire[18], 0x8d);
    assert_eq!(wire[21], 0x01);
    assert_eq!(wire[22], 0x88);
    let decoded = UscDescriptor::decode(&wire).expect("decode USC descriptor");
    assert_eq!(decoded, desc);

    assert_eq!(
        UscDescriptor {
            uniform_gpu_va: 0x15_0004_2502,
            ..desc
        }
        .encode(),
        Err(UscError::MisalignedUniformVa(0x15_0004_2502))
    );
}

#[test]
fn reference_kernels_assemble_decode_and_verify() {
    let wm = build_write_magic(0xdead_beef, 0x15_0000_1000, 0x0).expect("write_magic");
    let decoded_wm = decode_program(&wm.code).expect("decode write_magic");
    assert_eq!(decoded_wm.len(), 5);
    assert_eq!(wm.report.gpr_count, 2);
    assert_eq!(wm.usc_descriptor[22], 0x88);

    let fill = build_fill_u32(0x1234_5678, 0x15_0000_2000, 0x40).expect("fill_u32");
    assert_eq!(decode_program(&fill.code).expect("decode fill").len(), 5);

    let vadd = build_vector_add_f32(0x15_0000_3000, 0x80).expect("vector_add_f32");
    assert_eq!(decode_program(&vadd.code).expect("decode vadd").len(), 9);
    assert_eq!(vadd.report.gpr_count, 4);
    assert_eq!(vadd.report.max_uniform_used, Some(5));
}

#[test]
fn simulate_reference_kernels_bit_exact() {
    use agx_codegen::{SimMemory, simulate_binary};

    let base_va = 0x15_0000_0000_u64;

    // 1. write_magic
    let wm = build_write_magic(0xdead_beef, base_va, 0).expect("write_magic");
    let mut mem = SimMemory::new(base_va, 64, vec![base_va as u32, (base_va >> 32) as u32], 0);
    simulate_binary(&wm, [1, 1, 1], [1, 1, 1], &mut mem, 1024).expect("sim write_magic");
    assert_eq!(mem.read_u32(0), Some(0xdead_beef));

    // 2. fill_u32 (64 elements)
    let fill = build_fill_u32(0x1234_5678, base_va, 0).expect("fill_u32");
    let mut mem = SimMemory::new(
        base_va,
        64 * 4,
        vec![base_va as u32, (base_va >> 32) as u32],
        0,
    );
    simulate_binary(&fill, [2, 1, 1], [32, 1, 1], &mut mem, 1024).expect("sim fill_u32");
    for i in 0..64 {
        assert_eq!(mem.read_u32(i * 4), Some(0x1234_5678));
    }

    // 3. vector_add_f32 (64 floats: A at +0, B at +256, C at +512)
    let vadd = build_vector_add_f32(base_va, 0).expect("vector_add_f32");
    let va_a = base_va;
    let va_b = base_va + 256;
    let va_c = base_va + 512;
    let uniforms = vec![
        va_a as u32,
        (va_a >> 32) as u32,
        va_b as u32,
        (va_b >> 32) as u32,
        va_c as u32,
        (va_c >> 32) as u32,
    ];
    let mut mem = SimMemory::new(base_va, 768, uniforms, 0);
    for i in 0..64usize {
        mem.write_f32(i * 4, (i as f32) * 1.5).expect("write A");
        mem.write_f32(256 + i * 4, (i as f32) * 0.25 + 1.0)
            .expect("write B");
    }
    simulate_binary(&vadd, [2, 1, 1], [32, 1, 1], &mut mem, 1024).expect("sim vector_add");
    for i in 0..64usize {
        let expected = (i as f32) * 1.5 + ((i as f32) * 0.25 + 1.0);
        assert_eq!(mem.read_f32(512 + i * 4), Some(expected));
    }
}

#[test]
fn ptx_to_kir_to_agx_binary_saxpy_simulates_bit_exact() {
    use agx_codegen::{LowerConfig, SimMemory, lower_kir_kernel, simulate_binary};

    let ptx = r#"
.version 8.0
.target sm_89
.address_size 64

.visible .entry saxpy(
    .param .u32 n,
    .param .f32 alpha,
    .param .u64 x_ptr,
    .param .u64 y_ptr
)
{
    .reg .pred %p1;
    .reg .b32 %r<6>;
    .reg .f32 %f<4>;
    .reg .b64 %rd<7>;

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

    let module = kir::ptx::lower(ptx).expect("lower saxpy PTX to KIR");
    let kernel = &module.kernels[0];
    let lowered = lower_kir_kernel(kernel, LowerConfig::default()).expect("lower KIR to AgxBinary");

    // Verify bijective decode of the emitted binary.
    let decoded = decode_program(&lowered.binary.code).expect("decode lowered saxpy");
    assert!(!decoded.is_empty());

    // Launch 64 threads (2x32) with n=50 so 14 threads exercise the `ICmpGeBranch` guard!
    let n: u32 = 50;
    let alpha: f32 = 2.5;
    let base_va = 0x15_0000_0000_u64;
    let x_va = base_va;
    let y_va = base_va + 256;

    // Build uniform buffer matching kernel param offsets + [ntid.x, ntid.y, ntid.z].
    let mut uniforms = vec![0u32; usize::from(lowered.uniform_regs)];
    let put_u32 = |u: &mut [u32], byte_off: u64, v: u32| {
        u[(byte_off / 4) as usize] = v;
    };
    let put_u64 = |u: &mut [u32], byte_off: u64, v: u64| {
        u[(byte_off / 4) as usize] = v as u32;
        u[(byte_off / 4) as usize + 1] = (v >> 32) as u32;
    };
    put_u32(&mut uniforms, kernel.params[0].offset, n);
    put_u32(&mut uniforms, kernel.params[1].offset, alpha.to_bits());
    put_u64(&mut uniforms, kernel.params[2].offset, x_va);
    put_u64(&mut uniforms, kernel.params[3].offset, y_va);
    let nb = usize::from(lowered.ntid_uniform_base);
    uniforms[nb] = 32; // ntid.x
    uniforms[nb + 1] = 1;
    uniforms[nb + 2] = 1;

    let mut mem = SimMemory::new(base_va, 512, uniforms, 0);
    for i in 0..64usize {
        mem.write_f32(i * 4, (i as f32) * 0.5).expect("write x");
        mem.write_f32(256 + i * 4, 1.25).expect("write y");
    }

    simulate_binary(&lowered.binary, [2, 1, 1], [32, 1, 1], &mut mem, 1024)
        .expect("simulate lowered saxpy");

    for i in 0..64usize {
        let got = mem.read_f32(256 + i * 4).expect("read y");
        let expected = if i < n as usize {
            alpha.mul_add((i as f32) * 0.5, 1.25)
        } else {
            1.25 // untouched by out-of-bounds threads!
        };
        assert_eq!(got, expected, "mismatch at element {i}");
    }
}

#[test]
fn simulator_rejoins_cta_and_orders_device_writes() {
    use agx_codegen::{SimMemory, simulate_binary};
    let mut binary = build_write_magic(42, 0x15_0000_0000, 0).expect("assemble");
    let mut insts = decode_program(&binary.code).expect("decode");
    let pos = insts.len() - 1;
    insts.insert(pos, AgxInst::ThreadgroupBarrier);
    binary.code = encode_program(&insts).expect("barrier");
    let mut mem = SimMemory::new(0, 4, vec![0, 0], 0);
    simulate_binary(&binary, [1; 3], [64, 1, 1], &mut mem, 100).expect("two warps rejoin");
    assert_eq!(mem.read_u32(0), Some(42));
    insts[pos] = AgxInst::MemoryBarrier {
        scope: BarrierScope::Device,
    };
    binary.code = encode_program(&insts).expect("device fence");
    let mut mem = SimMemory::new(0, 4, vec![0, 0], 0);
    simulate_binary(&binary, [2, 1, 1], [64, 1, 1], &mut mem, 100).expect("device visibility");
    assert_eq!(mem.read_u32(0), Some(42));
    let (bytes, _) =
        agx_codegen::hw_g13::encode_silicon_g13(&insts).expect("device scope encoding");
    assert!(bytes.windows(14).any(|w| w
        == [
            0xf5, 0x96, 0xf5, 0x33, 0xf5, 0x9a, 0xf5, 0x9e, 0xf5, 3, 0xf5, 0x99, 0xf5, 0x9d
        ]));
}

#[test]
fn raw_lowering_rejects_malformed_kir_and_full_parameter_overlaps() {
    use agx_codegen::{
        LowerConfig, LowerError, lower_kir_kernel, lower_kir_to_silicon_bundle,
        validate_g13_capabilities,
    };
    let module: kir::ir::Module =
        "kir 1\nkernel sample 0 0 12\nparam a i32 0 8\nparam b i32 8 4\nblock ^0\n  ret\nend\n"
            .parse()
            .expect("valid array layout");
    let mut kernel = module.kernels[0].clone();
    assert!(kernel.verify().is_ok());
    kernel.params[1].offset = 4;
    assert!(matches!(
        validate_g13_capabilities(&kernel),
        Err(LowerError::InvalidKir(_))
    ));
    kernel.params.pop();
    kernel.layout.param = 4;
    assert!(matches!(
        lower_kir_kernel(&kernel, LowerConfig::default()),
        Err(LowerError::InvalidKir(_))
    ));
    kernel.layout.param = 8;
    kernel.blocks.clear();
    assert!(matches!(
        lower_kir_to_silicon_bundle(&kernel, LowerConfig::default()),
        Err(LowerError::InvalidKir(_))
    ));
}

#[test]
fn scoreboard_policies_bound_each_encoded_group_and_drain_at_exit() {
    use agx_codegen::{
        ScoreboardPolicy, VBase, VBlock, VInst, VProgram, VTerm,
        opt::allocate_and_emit_with_options,
    };
    let mut p = VProgram::new("stores", 2, 0);
    let r = p.fresh_vreg();
    let mut insts = vec![VInst::MovImm32 { dst: r, imm: 0 }];
    insts.extend(
        [VInst::DeviceStore {
            src: r,
            index: r,
            base: VBase::UniformPair(UniformReg(0)),
            shift: 2,
            format: MemFormat::U32,
        }; 19],
    );
    p.blocks.push(VBlock {
        insts,
        term: VTerm::Stop,
    });
    for policy in [
        ScoreboardPolicy::RoundRobin,
        ScoreboardPolicy::DualSlot,
        ScoreboardPolicy::BatchSlotZero,
    ] {
        let (program, _) = allocate_and_emit_with_options(&p, false, policy).expect("allocation");
        let mut pending = [0; 2];
        for inst in program {
            match inst {
                AgxInst::DeviceStore { scoreboard, .. } => {
                    pending[usize::from(scoreboard & 1)] += 1
                }
                AgxInst::Wait { slot } => pending[usize::from(slot & 1)] = 0,
                AgxInst::Stop => assert_eq!(pending, [0, 0]),
                _ => {}
            }
            assert!(pending.iter().all(|&count| count <= 8));
        }
    }
}

#[test]
fn silicon_epilogue_waits_after_mask_and_does_not_duplicate_wait() {
    use agx_codegen::hw_g13::encode_silicon_g13;
    let stop = AgxInst::Stop;
    assert_eq!(
        encode_silicon_g13(&[stop]).expect("empty").0,
        [0x38, 0, 0x88, 0]
    );
    assert_eq!(
        encode_silicon_g13(&[AgxInst::Wait { slot: 7 }, stop])
            .expect("waited")
            .0,
        [0x38, 1, 0x88, 0]
    );
    let test = Reg::r32(2);
    let code = encode_silicon_g13(&[
        AgxInst::MovImm32 { dst: test, imm: 1 },
        AgxInst::Mask { test, zero: false },
        AgxInst::Nop,
        AgxInst::EndMask,
        stop,
    ])
    .expect("masked")
    .0;
    assert!(code.ends_with(&[0x38, 0, 0x88, 0]));
}
