// SPDX-License-Identifier: MIT OR Apache-2.0
//! Offline unit and integration tests for the clean-room Apple G13 hardware bit-exact ISA
//! encoder, decoder, IR lowerer, and `write_magic` assembler.

use std::error::Error;

use agx_codegen::{
    AgxInst, BaseAddr, CodecError, HwAluSrc, HwG13Inst, HwReg, HwSysReg, MAX_MOV_IMM16,
    MAX_MOV_IMM24, MemFormat, Reg, Src, SysReg, USC_DESCRIPTOR_LEN, UniformReg, UscDescriptor,
    assemble_hw_g13_write_magic, assemble_silicon_write_magic, decode_hw_g13, encode_hw_g13,
    lower_to_hw_g13,
};

#[test]
fn silicon_write_magic_matches_applegpu_disassembled_bytes() -> Result<(), Box<dyn Error>> {
    let bin = assemble_silicon_write_magic(0xcafe_f00d, 0x15_0000_8000, 0x0)?;
    assert_eq!(
        bin.code,
        vec![
            0x62, 0x01, 0x0d, 0xf0, 0xfe, 0xca, // mov_imm r0, 0xcafef00d
            0x45, 0x01, 0x00, 0x0d, 0x00, 0xc8, 0x12,
            0x00, // device_store 0, i32, x, r0, u0_u1, 0, lsl 2
            0x38, 0x00, // wait 0
            0x88, 0x00, // stop
        ]
    );
    let usc = UscDescriptor::decode(&bin.usc_descriptor)?;
    assert_eq!(usc.uniform_gpu_va, 0x15_0000_8000);
    assert_eq!(usc.uniform_half_regs, 4);
    assert_eq!(usc.shader_pc_offset, 0x0);
    assert_eq!(usc.register_count, 2);
    Ok(())
}

#[test]
fn control_instructions_match_exact_g13_bytes() -> Result<(), Box<dyn Error>> {
    assert_eq!(encode_hw_g13(&[HwG13Inst::Nop])?, vec![0x00, 0x00]);
    assert_eq!(encode_hw_g13(&[HwG13Inst::Stop])?, vec![0x88, 0x00]);
    assert_eq!(
        encode_hw_g13(&[HwG13Inst::ThreadgroupBarrier])?,
        vec![0x68, 0x00]
    );

    for slot in 0..=7u8 {
        let bytes = encode_hw_g13(&[HwG13Inst::Wait(slot)])?;
        assert_eq!(bytes, vec![0x38, slot]);
        let decoded = decode_hw_g13(&bytes)?;
        assert_eq!(decoded, vec![HwG13Inst::Wait(slot)]);
    }
    Ok(())
}

#[test]
fn get_sr_matches_m1_g13_hardware_golden_vector() -> Result<(), Box<dyn Error>> {
    // Real M1 G13 disassembly vector from Dougall Johnson's `applegpu` docs:
    // `72 11 10 04` => `get_sr r4, sr80 (thread_position_in_grid.x)`
    let inst = HwG13Inst::GetSr {
        dst: HwReg::r32(4),
        sr: HwSysReg::ThreadPosInGridX,
    };
    let bytes = encode_hw_g13(&[inst])?;
    assert_eq!(bytes, vec![0x72, 0x11, 0x10, 0x04]);
    assert_eq!(decode_hw_g13(&bytes)?, vec![inst]);

    let all_srs = [
        HwSysReg::ThreadgroupPosX,
        HwSysReg::ThreadgroupPosY,
        HwSysReg::ThreadgroupPosZ,
        HwSysReg::ThreadPosInThreadgroupX,
        HwSysReg::ThreadPosInThreadgroupY,
        HwSysReg::ThreadPosInThreadgroupZ,
        HwSysReg::ThreadIndexInSimdgroup,
        HwSysReg::ThreadPosInGridX,
        HwSysReg::ThreadPosInGridY,
        HwSysReg::ThreadPosInGridZ,
    ];
    let regs = [
        HwReg::r32(0),
        HwReg::r32(31),
        HwReg::r32(32),
        HwReg::r32(127),
        HwReg::r16_lo(5),
        HwReg::r16_hi(127),
    ];
    for sr in all_srs {
        for dst in regs {
            let i = HwG13Inst::GetSr { dst, sr };
            let enc = encode_hw_g13(&[i])?;
            assert_eq!(enc.len(), 4);
            assert_eq!(enc.len(), i.encoded_len());
            assert_eq!(decode_hw_g13(&enc)?, vec![i]);
        }
    }
    Ok(())
}

#[test]
fn mov_imm_short_and_long_forms_round_trip() -> Result<(), Box<dyn Error>> {
    let cases = [
        // 4-byte short form: dst.half_index < 64 && imm <= 0xffff
        (HwReg::r16_lo(0), 0xbeef, 4usize),
        (HwReg::r16_hi(0), 0xdead, 4usize),
        (HwReg::r32(0), 0x0000, 4usize),
        (HwReg::r32(31), MAX_MOV_IMM16, 4usize),
        // 6-byte long form: imm > 0xffff
        (HwReg::r32(0), 0x0001_0000, 6usize),
        (HwReg::r32(7), MAX_MOV_IMM24, 6usize),
        // 6-byte long form: high register (half_index >= 64)
        (HwReg::r32(32), 0x0001, 6usize),
        (HwReg::r32(127), 0x00ab_cdef, 6usize),
        (HwReg::r16_hi(127), 0x1234, 6usize),
    ];

    for (dst, imm, expected_len) in cases {
        let inst = HwG13Inst::MovImm { dst, imm };
        assert_eq!(inst.encoded_len(), expected_len);
        let bytes = encode_hw_g13(&[inst])?;
        assert_eq!(bytes.len(), expected_len);
        assert_eq!(bytes[0], 0x62);
        let long_bit = (bytes[1] & 0x80) != 0;
        assert_eq!(long_bit, expected_len == 6);
        assert_eq!(decode_hw_g13(&bytes)?, vec![inst]);
    }
    Ok(())
}

#[test]
fn device_load_and_store_short_and_long_round_trip() -> Result<(), Box<dyn Error>> {
    let insts = [
        // 6-byte short load from uniform pair u0_u1
        HwG13Inst::DeviceLoad {
            dst: HwReg::r32(0),
            base: BaseAddr::UniformPair(UniformReg(0)),
            index: HwReg::r32(1),
            shift: 2,
            format: MemFormat::U32,
            mask: 0x1,
            scoreboard: 0,
        },
        // 6-byte short store to uniform pair u4_u5 with quad mask and scoreboard 7
        HwG13Inst::DeviceStore {
            src: HwReg::r32(4),
            base: BaseAddr::UniformPair(UniformReg(4)),
            index: HwReg::r32(2),
            shift: 3,
            format: MemFormat::U64,
            mask: 0xf,
            scoreboard: 7,
        },
        // 8-byte long load with high GPR base pair r126_r127 and high dest r120
        HwG13Inst::DeviceLoad {
            dst: HwReg::r32(120),
            base: BaseAddr::RegPair(126),
            index: HwReg::r16_hi(90),
            shift: 1,
            format: MemFormat::U16,
            mask: 0x3,
            scoreboard: 3,
        },
        // 8-byte long store with high uniform pair u254_u255
        HwG13Inst::DeviceStore {
            src: HwReg::r16_lo(10),
            base: BaseAddr::UniformPair(UniformReg(254)),
            index: HwReg::r32(64),
            shift: 0,
            format: MemFormat::U8,
            mask: 0x5,
            scoreboard: 5,
        },
    ];

    assert_eq!(insts[0].encoded_len(), 6);
    assert_eq!(insts[1].encoded_len(), 6);
    assert_eq!(insts[2].encoded_len(), 8);
    assert_eq!(insts[3].encoded_len(), 8);

    // Check hardware opcode prefixes: 0x05 for load, 0x45 for store.
    let load0 = encode_hw_g13(&[insts[0]])?;
    assert_eq!(load0[0], 0x05);
    assert_eq!(load0[1], 0x01); // S=1, D=0, L=0

    let store0 = encode_hw_g13(&[insts[1]])?;
    assert_eq!(store0[0], 0x45);

    let full_bytes = encode_hw_g13(&insts)?;
    assert_eq!(full_bytes.len(), 6 + 6 + 8 + 8);
    let decoded = decode_hw_g13(&full_bytes)?;
    assert_eq!(decoded, insts);
    assert_eq!(encode_hw_g13(&decoded)?, full_bytes);
    Ok(())
}

#[test]
fn alu_instructions_short_and_long_round_trip() -> Result<(), Box<dyn Error>> {
    let insts = [
        // 6-byte short FAdd, FMul, IAdd, FFma
        HwG13Inst::FAdd {
            dst: HwReg::r32(3),
            a: HwAluSrc::Reg(HwReg::r32(1)),
            b: HwAluSrc::Reg(HwReg::r32(2)),
        },
        HwG13Inst::FMul {
            dst: HwReg::r16_lo(5),
            a: HwAluSrc::Reg(HwReg::r16_hi(4)),
            b: HwAluSrc::Uniform(UniformReg(8)),
        },
        HwG13Inst::IAdd {
            dst: HwReg::r32(6),
            a: HwAluSrc::Reg(HwReg::r32(0)),
            b: HwAluSrc::Imm8(42),
        },
        HwG13Inst::FFma {
            dst: HwReg::r32(7),
            a: HwAluSrc::Reg(HwReg::r32(1)),
            b: HwAluSrc::Reg(HwReg::r32(2)),
            c: HwAluSrc::Reg(HwReg::r32(3)),
        },
        // 8-byte long forms with operands >= 64
        HwG13Inst::FAdd {
            dst: HwReg::r32(127),
            a: HwAluSrc::Uniform(UniformReg(200)),
            b: HwAluSrc::Imm8(255),
        },
        HwG13Inst::FMul {
            dst: HwReg::r32(10),
            a: HwAluSrc::Reg(HwReg::r32(99)),
            b: HwAluSrc::Reg(HwReg::r16_hi(127)),
        },
        HwG13Inst::IAdd {
            dst: HwReg::r16_hi(80),
            a: HwAluSrc::Imm8(128),
            b: HwAluSrc::Uniform(UniformReg(255)),
        },
        HwG13Inst::FFma {
            dst: HwReg::r32(2),
            a: HwAluSrc::Reg(HwReg::r32(1)),
            b: HwAluSrc::Reg(HwReg::r32(2)),
            c: HwAluSrc::Reg(HwReg::r32(100)),
        },
    ];

    for (idx, &inst) in insts.iter().enumerate() {
        let expected_len = if idx < 4 { 6 } else { 8 };
        assert_eq!(inst.encoded_len(), expected_len);
        let bytes = encode_hw_g13(&[inst])?;
        assert_eq!(bytes.len(), expected_len);
    }

    let bytes = encode_hw_g13(&insts)?;
    assert_eq!(bytes.len(), 4 * 6 + 4 * 8);
    let decoded = decode_hw_g13(&bytes)?;
    assert_eq!(decoded, insts);
    assert_eq!(encode_hw_g13(&decoded)?, bytes);
    Ok(())
}

#[test]
fn lower_to_hw_g13_bridges_vector_add_and_32bit_immediates() -> Result<(), Box<dyn Error>> {
    let ir = [
        AgxInst::GetSr {
            dst: Reg::r32(0),
            sr: SysReg::ThreadPosInGridX,
        },
        AgxInst::MovImm32 {
            dst: Reg::r32(4),
            imm: 0xdead_beef,
        },
        AgxInst::Mov {
            dst: Reg::r32(5),
            src: Src::Reg(Reg::r32(4)),
        },
        AgxInst::DeviceLoad {
            dst: Reg::r32(1),
            base: BaseAddr::UniformPair(UniformReg(0)),
            index: Reg::r32(0),
            shift: 2,
            format: MemFormat::U32,
            scoreboard: 0,
        },
        AgxInst::DeviceLoad {
            dst: Reg::r32(2),
            base: BaseAddr::UniformPair(UniformReg(2)),
            index: Reg::r32(0),
            shift: 2,
            format: MemFormat::U32,
            scoreboard: 1,
        },
        AgxInst::Wait { slot: 0 },
        AgxInst::Wait { slot: 1 },
        AgxInst::FAdd {
            dst: Reg::r32(3),
            a: Reg::r32(1),
            b: Reg::r32(2),
        },
        AgxInst::FMul {
            dst: Reg::r32(3),
            a: Reg::r32(3),
            b: Reg::r32(1),
        },
        AgxInst::FFma {
            dst: Reg::r32(3),
            a: Reg::r32(3),
            b: Reg::r32(2),
            c: Reg::r32(1),
        },
        AgxInst::IAdd {
            dst: Reg::r32(0),
            a: Src::Reg(Reg::r32(0)),
            b: Src::Imm16(1),
        },
        AgxInst::ThreadgroupBarrier,
        AgxInst::DeviceStore {
            src: Reg::r32(3),
            base: BaseAddr::UniformPair(UniformReg(4)),
            index: Reg::r32(0),
            shift: 2,
            format: MemFormat::U32,
            scoreboard: 0,
        },
        AgxInst::Wait { slot: 0 },
        AgxInst::Stop,
    ];

    let hw = lower_to_hw_g13(&ir)?;
    // MovImm32 0xdead_beef expands into two 16-bit half-reg MovImm instructions.
    assert_eq!(hw.len(), ir.len() + 1);
    assert_eq!(
        hw[1],
        HwG13Inst::MovImm {
            dst: HwReg::r16_lo(4),
            imm: 0xbeef,
        }
    );
    assert_eq!(
        hw[2],
        HwG13Inst::MovImm {
            dst: HwReg::r16_hi(4),
            imm: 0xdead,
        }
    );

    let encoded = encode_hw_g13(&hw)?;
    let decoded = decode_hw_g13(&encoded)?;
    assert_eq!(decoded, hw);
    assert_eq!(encode_hw_g13(&decoded)?, encoded);
    Ok(())
}

#[test]
fn assemble_hw_g13_write_magic_emits_verified_binary_and_usc() -> Result<(), Box<dyn Error>> {
    let uniform_va = 0x10_0000_1000u64;
    let pc_offset = 0x40u32;
    let bin = assemble_hw_g13_write_magic(0xdead_beef, uniform_va, pc_offset)?;

    assert_eq!(bin.name, "hw_g13_write_magic");
    assert_eq!(bin.usc_descriptor.len(), USC_DESCRIPTOR_LEN);
    assert_eq!(bin.report.gpr_count, 2);

    // 4 (mov r0l) + 4 (mov r0h) + 4 (mov r1, 0) + 6 (device_store) + 2 (wait 0) + 2 (stop) = 22 B
    assert_eq!(bin.code.len(), 22);
    assert_eq!(&bin.code[0..4], &[0x62, 0x00, 0xef, 0xbe]);
    assert_eq!(&bin.code[4..8], &[0x62, 0x02, 0xad, 0xde]);
    assert_eq!(&bin.code[8..12], &[0x62, 0x05, 0x00, 0x00]);
    assert_eq!(bin.code[12], 0x45); // device_store
    assert_eq!(&bin.code[18..20], &[0x38, 0x00]); // wait 0
    assert_eq!(&bin.code[20..22], &[0x88, 0x00]); // stop

    let decoded_insts = decode_hw_g13(&bin.code)?;
    assert_eq!(decoded_insts.len(), 6);
    assert_eq!(encode_hw_g13(&decoded_insts)?, bin.code);

    let decoded_usc = UscDescriptor::decode(&bin.usc_descriptor)?;
    assert_eq!(decoded_usc.uniform_gpu_va, uniform_va);
    assert_eq!(decoded_usc.uniform_start_half, 0);
    assert_eq!(decoded_usc.uniform_half_regs, 4);
    assert_eq!(decoded_usc.shared_bytes, 0);
    assert_eq!(decoded_usc.shader_pc_offset, pc_offset);
    assert_eq!(decoded_usc.register_count, 2);
    Ok(())
}

#[test]
fn invalid_encodings_and_corrupted_bytes_are_rejected() {
    // Scoreboard out of range.
    assert_eq!(
        encode_hw_g13(&[HwG13Inst::Wait(8)]),
        Err(CodecError::InvalidScoreboard(8))
    );

    // MovImm > 24 bits.
    assert!(matches!(
        encode_hw_g13(&[HwG13Inst::MovImm {
            dst: HwReg::r32(0),
            imm: 0x0100_0000,
        }]),
        Err(CodecError::InvalidField { .. })
    ));

    // Misaligned 32-bit HwReg (odd half_index).
    assert!(matches!(
        encode_hw_g13(&[HwG13Inst::GetSr {
            dst: HwReg::from_half(3, true),
            sr: HwSysReg::ThreadPosInGridX,
        }]),
        Err(CodecError::InvalidField { .. })
    ));

    // Invalid memory shift and zero mask.
    assert_eq!(
        encode_hw_g13(&[HwG13Inst::DeviceLoad {
            dst: HwReg::r32(0),
            base: BaseAddr::UniformPair(UniformReg(0)),
            index: HwReg::r32(1),
            shift: 4,
            format: MemFormat::U32,
            mask: 0x1,
            scoreboard: 0,
        }]),
        Err(CodecError::InvalidShift(4))
    );
    assert!(matches!(
        encode_hw_g13(&[HwG13Inst::DeviceStore {
            src: HwReg::r32(0),
            base: BaseAddr::UniformPair(UniformReg(0)),
            index: HwReg::r32(1),
            shift: 2,
            format: MemFormat::U32,
            mask: 0,
            scoreboard: 0,
        }]),
        Err(CodecError::InvalidField { .. })
    ));

    // Truncated stream, unknown opcode, and non-zero reserved bits.
    assert_eq!(
        decode_hw_g13(&[0x88]),
        Err(CodecError::TruncatedInstruction {
            offset: 0,
            needed: 2,
        })
    );
    assert_eq!(
        decode_hw_g13(&[0xff, 0x00]),
        Err(CodecError::UnknownOpcode {
            offset: 0,
            opcode: 0xff,
        })
    );
    assert!(matches!(
        decode_hw_g13(&[0x88, 0x01]),
        Err(CodecError::InvalidField { .. })
    ));
    assert!(matches!(
        decode_hw_g13(&[0x72, 0x11, 0x10, 0xf4]),
        Err(CodecError::InvalidField { .. })
    ));
}

#[test]
fn silicon_vec_add_and_vec_mul_match_applegpu_disassembled_bytes() -> Result<(), Box<dyn Error>> {
    use agx_codegen::{assemble_silicon_vec_add, assemble_silicon_vec_mul};

    let uniform_va = 0x15_0000_8000u64;
    let pc_off = 0x0u32;

    let add = assemble_silicon_vec_add(uniform_va, pc_off)?;
    let mul = assemble_silicon_vec_mul(uniform_va, pc_off)?;

    // Verified instruction-by-instruction via MIT applegpu/disassemble.py & Mesa agx_pack.c.
    // Note: `i32` format already scales index by 4 bytes (`item_size = 4`), so additional
    // `shift = 0` (`lsl 0`) addresses contiguous `f32` elements (`base + r0 * 4`).
    let expected_add: [u8; 40] = [
        0x72, 0x01, 0x10, 0x04, // get_sr r0, thread_position_in_grid.x
        0x05, 0x09, 0x00, 0x0e, 0x00, 0xc0, 0x12,
        0x00, // device_load 0, i32, x, r1, u0_u1, r0, unsigned
        0x05, 0x11, 0x04, 0x0e, 0x00, 0xc0, 0x12,
        0x00, // device_load 0, i32, x, r2, u2_u3, r0, unsigned
        0x38, 0x00, // wait 0
        0x2a, 0x8d, 0x42, 0x42, 0x24, 0x00, // fadd32 r3, r1, r2
        0x45, 0x19, 0x08, 0x0e, 0x00, 0xc0, 0x12,
        0x00, // device_store 0, i32, x, r3, u4_u5, r0, unsigned
        0x38, 0x00, // wait 0
        0x88, 0x00, // stop
    ];
    let mut expected_mul = expected_add;
    expected_mul[0x16] = 0x1a; // fmul32 r3, r1, r2

    assert_eq!(add.code.as_slice(), &expected_add);
    assert_eq!(mul.code.as_slice(), &expected_mul);
    assert_eq!(add.usc_descriptor, mul.usc_descriptor);

    let usc = UscDescriptor::decode(&add.usc_descriptor)?;
    assert_eq!(usc.uniform_gpu_va, uniform_va);
    assert_eq!(usc.uniform_start_half, 0);
    assert_eq!(usc.uniform_half_regs, 12);
    assert_eq!(usc.shared_bytes, 0);
    assert_eq!(usc.shader_pc_offset, pc_off);
    assert_eq!(usc.register_count, 2);
    Ok(())
}

#[test]
fn ptx_saxpy_and_shared_reverse_compile_to_silicon_g13_bytes() -> Result<(), Box<dyn Error>> {
    use agx_codegen::{LowerConfig, assemble_silicon_shared_reverse, lower_kir_to_silicon};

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
    let module = kir::ptx::lower(ptx)?;
    let cfg = LowerConfig {
        uniform_gpu_va: 0x15_0001_0000,
        shader_pc_offset: 0,
        ..LowerConfig::default()
    };
    let saxpy = lower_kir_to_silicon(&module.kernels[0], cfg)?;
    // Starts with `mov_imm r0l, 0` (62 00 00 00) for exec-mask counter, ends with `pop_exec` +
    // `stop`.
    assert_eq!(&saxpy.binary.code[..4], &[0x62, 0x00, 0x00, 0x00]);
    assert_eq!(
        &saxpy.binary.code[saxpy.binary.code.len() - 8..],
        &[0x52, 0x0e, 0x00, 0x00, 0x00, 0x00, 0x88, 0x00]
    );
    let usc_saxpy = UscDescriptor::decode(&saxpy.binary.usc_descriptor)?;
    assert_eq!(usc_saxpy.uniform_gpu_va, 0x15_0001_0000);
    assert_eq!(usc_saxpy.shared_bytes, 0);
    assert!(usc_saxpy.uniform_half_regs >= 18);

    let shrev = assemble_silicon_shared_reverse(0x15_0001_0000, 0)?;
    assert_eq!(shrev.code.len(), 66);
    assert_eq!(
        &shrev.code[shrev.code.len() - 4..],
        &[0x38, 0x00, 0x88, 0x00]
    );
    let usc_shrev = UscDescriptor::decode(&shrev.usc_descriptor)?;
    assert_eq!(usc_shrev.shared_bytes, 256);
    assert_eq!(shrev.usc_descriptor[8..12], 0x0100_914du32.to_le_bytes());

    println!(
        "PTX_SAXPY_SILICON_HEX={}",
        saxpy
            .binary
            .code
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect::<String>()
    );
    println!(
        "SHARED_REV_SILICON_HEX={}",
        shrev
            .code
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect::<String>()
    );
    Ok(())
}
