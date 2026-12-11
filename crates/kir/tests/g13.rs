use kir::interp::{FloatMode, Launch, run, run_with_float_mode};
use kir::ptx;

#[test]
fn g13_mode_is_opt_in_for_scalar_and_packed_arithmetic() {
    let module = ptx::lower(
        r#"
.entry fp_modes() {
    .reg .b64 %out;
    .reg .f32 %a, %b, %nearest, %directed;
    .reg .b32 %x, %y, %packed;
    mov.u64 %out, 0;
    mov.b32 %a, 0f00800000;
    mov.b32 %b, 0f807fffff;
    add.rn.f32 %nearest, %a, %b;
    add.rp.f32 %directed, %a, %b;
    mov.b32 %x, 0x80000400;
    mov.b32 %y, 0x3c003800;
    mul.rn.f16x2 %packed, %x, %y;
    st.global.f32 [%out], %nearest;
    st.global.f32 [%out+4], %directed;
    st.global.b32 [%out+8], %packed;
    ret;
}
"#,
    )
    .expect("lower floating-point instructions");
    let kernel = module
        .kernel("fp_modes")
        .expect("find floating-point kernel");
    let words = |bytes: [u8; 12]| -> [u32; 3] {
        std::array::from_fn(|index| u32::from_le_bytes(bytes.as_chunks::<4>().0[index]))
    };
    let mut baseline = [0; 12];
    run(kernel, Launch::default(), &[], &mut baseline, &[]).expect("execute PTX defaults");
    assert_eq!(words(baseline), [1, 1, 0x8000_0200]);

    let mut native = [0; 12];
    run_with_float_mode(
        kernel,
        Launch::default(),
        &[],
        &mut native,
        &[],
        FloatMode::G13,
    )
    .expect("execute G13 mode");
    assert_eq!(words(native), [0x0080_0000, 1, 0x0000_0200]);
}
