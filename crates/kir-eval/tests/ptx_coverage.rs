//! Exercise new G13 lowering paths without requiring nvcc or a GPU.
use kir_eval::{FloatMode, OptLevel, evaluate, load_case, parse_module_auto};

fn check(op: &str, limit: u32, expected: &[u32]) {
    check_lanes(op, limit, expected, true);
}

fn check_lanes(op: &str, limit: u32, expected: &[u32], guard: bool) {
    let branch = if guard { "@%p bra EXIT;" } else { "" };
    let source = format!(
        r#".version 8.0
.target sm_80
.address_size 64
.visible .entry test(.param .u64 src, .param .u64 dst, .param .u32 n) {{
    .reg .b16 %h<3>; .reg .b64 %rd<6>; .reg .b32 %r<5>; .reg .pred %p; .reg .f32 %f<2>;
    ld.param.u64 %rd1, [src];
    ld.param.u64 %rd2, [dst];
    ld.param.u32 %r1, [n];
    mov.u32 %r2, %tid.x;
    mul.wide.u32 %rd3, %r2, 4;
    add.s64 %rd4, %rd1, %rd3;
    ld.global.u32 %r3, [%rd4];
    setp.ge.u32 %p, %r3, %r1;
    {branch}
    add.s64 %rd5, %rd2, %rd3;
    {op}
    st.global.u32 [%rd5], %r4;
EXIT:
    ret;
}}"#
    );
    let (module, _) = parse_module_auto(&source).expect("PTX should lower");
    let case = load_case(&format!(
        r#"{{"block":[5,1,1],"bufs":{{"x":{{"u32":[0,1,2147483647,2147483648,4294967295]}},
        "z":{{"u32_fill":[42,5]}}}},"params":[{{"buf":"x"}},{{"buf":"z"}},{{"u32":{limit}}}],
        "check":{{"buf":"z","u32":{expected:?},"max_ulp":0}}}}"#
    ))
    .expect("valid fixture");
    for opt in [OptLevel::O0, OptLevel::O2 { unroll_factor: 4 }] {
        evaluate(&module, None, &case, FloatMode::G13, opt, None)
            .expect("CPU and G13 simulator must agree with expected bits");
    }
}

#[test]
fn unsigned_ge_preserves_order_at_sign_boundary_and_equality() {
    check("sub.s32 %r4, 1, %r3;", 1 << 31, &[1, 0, 0x80000002, 42, 42]);
    check(
        "neg.s32 %r4, %r3;",
        u32::MAX,
        &[0, u32::MAX, 0x80000001, 1 << 31, 42],
    );
    check("neg.s32 %r4, %r3;", 1, &[0, 42, 42, 42, 42]);
}

#[test]
fn constant_shift_does_not_wrap_the_shift_count() {
    for sh in [4, 5, 31, 32, 63] {
        let shifted = |v: u32| v.checked_shl(sh).unwrap_or(0);
        check(
            &format!("shl.b32 %r4, %r3, {sh};"),
            u32::MAX,
            &[0, shifted(1), shifted(0x7fff_ffff), shifted(1 << 31), 42],
        );
    }
}

#[test]
fn float_negation_only_toggles_the_sign_bit() {
    check(
        "mov.b32 %f0, %r3; neg.f32 %f1, %f0; mov.b32 %r4, %f1;",
        u32::MAX,
        &[0x80000000, 0x80000001, u32::MAX, 0, 42],
    );
}

#[test]
fn shift_counts_saturate_before_hardware_masking() {
    check("shr.s32 %r4, %r3, 128;", u32::MAX, &[0, 0, 0, u32::MAX, 42]);
    check("shr.u32 %r4, %r3, 31;", u32::MAX, &[0, 0, 0, 1, 42]);
    check("shl.b32 %r4, 1, %r3;", u32::MAX, &[1, 2, 0, 0, 42]);
    check("shr.u32 %r4, 256, %r3;", u32::MAX, &[256, 128, 0, 0, 42]);
}

#[test]
fn bitwise_and_minmax_preserve_all_bits() {
    check(
        "and.b32 %r4, %r3, 7; xor.b32 %r4, %r4, 2; or.b32 %r4, %r4, 8;",
        u32::MAX,
        &[10, 11, 13, 10, 42],
    );
    check(
        "not.b32 %r4, %r3; popc.b32 %r4, %r4;",
        u32::MAX,
        &[32, 31, 1, 31, 42],
    );
    check(
        "brev.b32 %r4, %r3;",
        u32::MAX,
        &[0, 1 << 31, 0xffff_fffe, 1, 42],
    );
    check("min.s32 %r4, %r3, 0;", u32::MAX, &[0, 0, 0, 1 << 31, 42]);
    check(
        "max.u32 %r4, %r3, 2;",
        u32::MAX,
        &[2, 2, 0x7fff_ffff, 1 << 31, 42],
    );
}

#[test]
fn grid_dimensions_come_from_launch_and_edges_swap_live_values() {
    // Lanes take different trip counts. Both loop-carried values are live on exit.
    let src = r#".version 8.0
.target sm_80
.address_size 64
.visible .entry swaps(.param .u64 dst) {
    .reg .b64 %rd<4>; .reg .b32 %r<10>; .reg .pred %p;
    ld.param.u64 %rd1, [dst];
    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.s32 %r4, %r1, %r2, %r3;
    mov.u32 %r5, %nctaid.x;
    mov.u32 %r6, %nctaid.y;
    mov.u32 %r7, %r4;
LOOP:
    mov.u32 %r8, %r6;
    mov.u32 %r6, %r5;
    mov.u32 %r5, %r8;
    sub.s32 %r7, %r7, 1;
    setp.ge.s32 %p, %r7, 0;
    @%p bra LOOP;
    mad.lo.s32 %r9, %r5, 10, %r6;
    mul.wide.u32 %rd2, %r4, 4;
    add.s64 %rd3, %rd1, %rd2;
    st.global.u32 [%rd3], %r9;
    ret;
}"#;
    let (module, _) = parse_module_auto(src).expect("loop PTX");
    let case = load_case(r#"{"grid":[2,1,1],"block":[3,1,1],"bufs":{"z":{"zeros":24}},"params":[{"buf":"z"}],"check":{"buf":"z","u32":[12,21,12,21,12,21]}}"#).expect("loop fixture");
    evaluate(
        &module,
        None,
        &case,
        FloatMode::G13,
        OptLevel::O2 { unroll_factor: 4 },
        None,
    )
    .expect("parallel copies");
}

#[test]
fn signed_unsigned_division_high_products_and_wide_shifts() {
    check(
        "div.s32 %r4, %r3, -3;",
        u32::MAX,
        &[0, 0, (-715827882i32) as u32, 715827882, 42],
    );
    check("rem.u32 %r4, %r3, 10;", u32::MAX, &[0, 1, 7, 8, 42]);
    check(
        "div.u32 %r4, 123, %r3;",
        u32::MAX,
        &[u32::MAX, 123, 0, 0, 42],
    );
    check(
        "mul.hi.s32 %r4, %r3, -3;",
        u32::MAX,
        &[0, u32::MAX, 0xffff_fffe, 1, 42],
    );
    check(
        "cvt.s64.s32 %rd1, %r3; shr.s64 %rd2, %rd1, 32; cvt.u32.u64 %r4, %rd2;",
        u32::MAX,
        &[0, 0, 0, u32::MAX, 42],
    );
}

#[test]
fn narrow_alu_and_leading_zero_count() {
    check(
        "cvt.u16.u32 %h1, %r3; shr.s16 %h2, %h1, 3; cvt.s32.s16 %r4, %h2;",
        u32::MAX,
        &[0, 0, u32::MAX, 0, 42],
    );
    check("clz.b32 %r4, %r3;", u32::MAX, &[32, 31, 1, 0, 42]);
    check("mov.u32 %r4, %lanemask_lt;", u32::MAX, &[0, 1, 3, 7, 42]);
}

#[test]
fn software_binary64_arithmetic_and_conversions_match_requested_rounding() {
    let edge = [
        0,
        1,
        2,
        0x000f_ffff_ffff_ffff,
        1 << 52,
        (1 << 52) + 1,
        0x8000_0000_0000_0000,
        0x8000_0000_0000_0001,
        0x8010_0000_0000_0000,
        1.0f64.to_bits(),
        (-1.0f64).to_bits(),
        1.0f64.to_bits() + 1,
        2f64.powi(-53).to_bits(),
        2f64.powi(-54).to_bits(),
        f64::MAX.to_bits(),
        f64::INFINITY.to_bits(),
        f64::NEG_INFINITY.to_bits(),
        0x7ff0000000000001,
        0xfff8000000000034,
    ];
    let mut pairs: Vec<_> = edge
        .iter()
        .flat_map(|&x| edge.iter().map(move |&y| (x, y)))
        .collect();
    let mut random = 0xfedcba9876543210_u64;
    let mut next = || {
        random ^= random << 13;
        random ^= random >> 7;
        random ^= random << 17;
        random
    };
    for _ in 0..256 {
        let x = next();
        let y = next();
        pairs.push((x, y));
        pairs.push((x, (x & (0x7ff << 52)) | (y & !(0x7ff << 52))));
    }
    for x in [-2.5f64, -1.5, -0.5, 0.5, 1.5, 2.5, 3.5] {
        pairs.push((x.to_bits(), 1f64.to_bits()));
    }
    let split = |x: u64| [x as u32, (x >> 32) as u32];
    let data: Vec<_> = pairs
        .iter()
        .flat_map(|&(x, y)| [x, y])
        .flat_map(split)
        .collect();
    for op in [
        "add.rm",
        "add.rp",
        "sub.rm",
        "sub.rp",
        "mul.rm",
        "mul.rp",
        "div.rm",
        "div.rp",
        "add",
        "sub",
        "mul",
        "div",
        "sqrt",
        "rsqrt",
        "fma",
        "cancel",
        "max",
        "cast",
        "narrow",
        "utoa",
        "trunc",
        "trunc64",
        "rni",
        "rzi",
        "i64",
        "recip_ftz",
    ] {
        let instruction = match op {
            "rni" => "cvt.rni.f64.f64 %fd3,%fd1;".to_string(),
            "rzi" => "cvt.rzi.f64.f64 %fd3,%fd1;".to_string(),
            "i64" => "cvt.rzi.s64.f64 %fd3,%fd1; cvt.rn.f64.s64 %fd3,%fd3;".to_string(),
            "recip_ftz" => "rcp.approx.ftz.f64 %fd3,%fd1;".to_string(),
            "utoa" => "cvt.rn.f32.u64 %f,%fd1; cvt.f64.f32 %fd3,%f;".to_string(),
            "trunc" => {
                "cvt.rzi.u32.f64 %r,%fd1; cvt.rn.f64.u32 %fd3,%r; mov.u32 %r,%tid.x;".to_string()
            }
            "trunc64" => "cvt.rzi.u64.f64 %fd3,%fd1; cvt.rn.f64.u64 %fd3,%fd3;".to_string(),
            "sqrt" => "sqrt.rn.f64 %fd3,%fd1;".to_string(),
            "rsqrt" => "rsqrt.approx.f64 %fd3,%fd1;".to_string(),
            "fma" => "fma.rn.f64 %fd3,%fd1,%fd2,%fd1;".to_string(),
            "cancel" => {
                "mul.rn.f64 %fd3,%fd1,%fd2; neg.f64 %fd3,%fd3; fma.rn.f64 %fd3,%fd1,%fd2,%fd3;"
                    .to_string()
            }
            "max" => "max.f64 %fd3,%fd1,%fd2;".to_string(),
            "cast" => "cvt.rn.f64.s64 %fd3,%fd1;".to_string(),
            "narrow" => "cvt.rn.f32.f64 %f,%fd1; cvt.f64.f32 %fd3,%f;".to_string(),
            directed if directed.contains('.') => format!("{op}.f64 %fd3,%fd1,%fd2;"),
            _ => format!("{op}.rn.f64 %fd3, %fd1, %fd2;"),
        };
        let source = format!(
            r#".version 8.0
.target sm_80
.address_size 64
.visible .entry test(.param .u64 src, .param .u64 dst) {{
.reg .b64 %rd<7>; .reg .b32 %r; .reg .f64 %fd<4>; .reg .f32 %f;
ld.param.u64 %rd1, [src];
ld.param.u64 %rd2, [dst];
mov.u32 %r, %tid.x;
mul.wide.u32 %rd3, %r, 16;
add.s64 %rd4, %rd1, %rd3;
ld.global.f64 %fd1, [%rd4];
ld.global.f64 %fd2, [%rd4+8];
{instruction}
mul.wide.u32 %rd5, %r, 8;
add.s64 %rd6, %rd2, %rd5;
st.global.f64 [%rd6], %fd3;
ret;
}}"#
        );
        let (module, _) = parse_module_auto(&source).expect("PTX should lower");
        if op.contains('.') {
            // The interpreter rounds the exact integer significand. Use its
            // complete output as the oracle for directed hardware expansions.
            let unrounded=load_case(&format!(r#"{{"block":[{},1,1],"bufs":{{"x":{{"u32":{data:?}}},"z":{{"zeros":{}}}}},"params":[{{"buf":"x"}},{{"buf":"z"}}]}}"#,pairs.len(),pairs.len()*8)).expect("directed fixture");
            evaluate(
                &module,
                None,
                &unrounded,
                FloatMode::G13,
                OptLevel::O2 { unroll_factor: 4 },
                None,
            )
            .expect("directed binary64 bit agreement");
            continue;
        }
        let expected: Vec<_> = pairs
            .iter()
            .map(|&(x, y)| {
                let (x, y) = (f64::from_bits(x), f64::from_bits(y));
                let z = match op {
                    "add" => x + y,
                    "sub" => x - y,
                    "mul" => x * y,
                    "div" => x / y,
                    "sqrt" => x.sqrt(),
                    "rsqrt" => x.sqrt().recip(),
                    "fma" => x.mul_add(y, x),
                    "cancel" => x.mul_add(y, -(x * y)),
                    "max" if x == 0.0 && y == 0.0 => f64::from_bits(x.to_bits() & y.to_bits()),
                    "max" => x.max(y),
                    "rni" => x.round_ties_even(),
                    "rzi" => x.trunc(),
                    "i64" => (x as i64) as f64,
                    "recip_ftz" => {
                        let flush = |n: f64| {
                            if n.is_subnormal() {
                                0.0f64.copysign(n)
                            } else {
                                n
                            }
                        };
                        flush(flush(x).recip())
                    }
                    "utoa" => f64::from(x.to_bits() as f32),
                    "trunc" => f64::from(x as u32),
                    "trunc64" => (x as u64) as f64,
                    "cast" => x.to_bits() as i64 as f64,
                    _ => f64::from(x as f32),
                };
                if z.is_nan() {
                    0x7ff8000000000000
                } else {
                    z.to_bits()
                }
            })
            .flat_map(split)
            .collect();
        let case=load_case(&format!(r#"{{"block":[{},1,1],"bufs":{{"x":{{"u32":{data:?}}},"z":{{"zeros":{}}}}},"params":[{{"buf":"x"}},{{"buf":"z"}}],"check":{{"buf":"z","u32":{expected:?},"max_ulp":0}}}}"#,pairs.len(),pairs.len()*8)).expect("double fixture");
        evaluate(&module, None, &case, FloatMode::G13, OptLevel::O0, None)
            .expect("binary64 bit agreement");
    }
}

#[test]
fn subword_load_store_and_vector_packing() {
    check(
        "ld.global.u16 %h1, [%rd4+2]; cvt.u32.u16 %r4, %h1;",
        u32::MAX,
        &[0, 0, 32767, 32768, 42],
    );
    check(
        "ld.global.v2.u16 {%h1,%h2}, [%rd4]; mov.b32 %r4, {%h2,%h1};",
        u32::MAX,
        &[0, 65536, 0xffff7fff, 32768, 42],
    );
    check(
        "st.global.u8 [%rd5+2], %r3; ld.global.u32 %r4, [%rd5];",
        u32::MAX,
        &[42, 65578, 0xff002a, 42, 42],
    );
}

#[test]
fn float_conversion_comparison_and_minimum_preserve_ieee_edges() {
    check(
        "cvt.rn.f32.s32 %f0, %r3; mov.b32 %r4, %f0;",
        u32::MAX,
        &[0, 0x3f800000, 0x4f000000, 0xcf000000, 42],
    );
    check(
        "cvt.rn.f32.u32 %f0, %r3; mov.b32 %r4, %f0;",
        u32::MAX,
        &[0, 0x3f800000, 0x4f000000, 0x4f000000, 42],
    );
    check(
        "mov.b32 %f0, %r3; setp.neu.f32 %p, %f0, 0f00000000; selp.u32 %r4, 1, 0, %p;",
        u32::MAX,
        &[0, 1, 1, 0, 42],
    );
    check(
        "mov.b32 %f0, %r3; min.f32 %f1, %f0, 0f00000000; mov.b32 %r4, %f1;",
        u32::MAX,
        &[0, 0, 0, 0x80000000, 42],
    );
    check(
        "mov.b32 %f0, %r3; cvt.f64.f32 %rd1, %f0; shr.u64 %rd1, %rd1, 32; cvt.u32.u64 %r4, %rd1;",
        u32::MAX,
        &[0, 0x36a00000, 0x7ff80000, 0x80000000, 42],
    );
}

#[test]
fn crossing_back_edges_resume_each_lane_at_its_target() {
    check(
        r#"mov.u32 %r4, 0;
    mul.lo.u32 %r1, %r2, 11;
A:  add.u32 %r4, %r4, 1;
    bra B;
B:  add.u32 %r4, %r4, 10;
    setp.lt.u32 %p, %r4, %r1;
    @%p bra A;
    setp.lt.u32 %p, %r4, 50;
    @%p bra B;"#,
        u32::MAX,
        &[51, 51, 52, 53, 42],
    );
}

#[test]
fn relaxed_atomics_return_old_values_and_synchronize_shared_histogram() {
    check(
        "atom.global.cas.b32 %r1, [%rd5], 42, %r3; ld.global.u32 %r2, [%rd5]; add.u32 %r4, %r1, %r2;",
        u32::MAX,
        &[42, 43, 0x80000029, 0x8000002a, 42],
    );
    let src = r#".version 8.0
.target sm_80
.address_size 64
.visible .entry test(.param .u64 dst) {
    .reg .b64 %rd; .reg .b32 %r<4>; .reg .pred %p;
    .extern .shared .align 4 .b8 bins[];
    ld.param.u64 %rd, [dst];
    mov.u32 %r1, %tid.x;
    setp.eq.u32 %p, %r1, 0;
    @%p st.shared.u32 [bins], 0;
    bar.sync 0;
    atom.shared.add.u32 %r2, [bins], 1;
    bar.sync 0;
    @!%p ret;
    ld.shared.u32 %r3, [bins];
    atom.global.add.u32 %r2, [%rd], %r3;
    ret;
}"#;
    let (module, _) = parse_module_auto(src).expect("atomic PTX");
    let case = load_case(r#"{"grid":[3,1,1],"block":[65,1,1],"dynamic_shared":4,"bufs":{"z":{"zeros":4}},"params":[{"buf":"z"}],"check":{"buf":"z","u32":[195]}}"#).expect("atomic case");
    evaluate(&module, None, &case, FloatMode::G13, OptLevel::O0, None)
        .expect("CTA and global atomic sums");
}

#[test]
fn static_globals_and_constants_have_independent_bindings() {
    let source = r#".version 8.0
.target sm_80
.address_size 64
.global .align 4 .u32 g = 7;
.const .align 4 .u32 c[2] = {23,55};
.visible .entry test(.param .u64 dst) {
    .reg .b64 %rd; .reg .b32 %r<4>;
    ld.param.u64 %rd, [dst];
    ld.const.u32 %r1, [c+4];
    atom.global.add.u32 %r2, [g], %r1;
    ld.global.u32 %r3, [g];
    st.global.u32 [%rd], %r2;
    st.global.u32 [%rd+4], %r3;
    ret;
}"#;
    let (module, _) = parse_module_auto(source).expect("static PTX");
    let case = load_case(r#"{"grid":[1,1,1],"block":[1,1,1],"bufs":{"z":{"zeros":8}},"params":[{"buf":"z"}],"check":{"buf":"z","u32":[7,62]}}"#).expect("static storage case");
    let result = evaluate(&module, None, &case, FloatMode::G13, OptLevel::O0, None)
        .expect("static data relocation");
    assert!(result.metrics.silicon.requires_module_arena);
}

#[test]
fn case_constants_override_only_the_named_constant_for_one_launch() {
    let source = r#".version 8.0
.target sm_80
.address_size 64
.global .align 4 .u32 g = 7;
.const .align 4 .u32 c[2] = {23,55};
.visible .entry test(.param .u64 dst) {
    .reg .b64 %rd; .reg .b32 %r<3>;
    ld.param.u64 %rd, [dst];
    ld.const.u32 %r1, [c+4];
    ld.global.u32 %r2, [g];
    st.global.u32 [%rd], %r1;
    st.global.u32 [%rd+4], %r2;
    ret;
}"#;
    let (module, _) = parse_module_auto(source).expect("constant symbol");
    let run = |bindings: &str, expected: u32| {
        let json = format!(
            r#"{{"constants":{{{bindings}}},"bufs":{{"z":{{"zeros":8}}}},"params":[{{"buf":"z"}}],"check":{{"buf":"z","u32":[{expected},7]}}}}"#
        );
        let case = load_case(&json).expect("valid case syntax");
        evaluate(&module, None, &case, FloatMode::G13, OptLevel::O0, None)
    };
    run(r#""c":{"u32":[1,99]}"#, 99).expect("launch override");
    run("", 55).expect("module initializer preserved");
    for invalid in [
        r#""c":{"u32":[1]}"#,
        r#""c":{"zeros":12}"#,
        r#""g":{"u32":[7]}"#,
        r#""missing":{"zeros":8}"#,
    ] {
        assert!(run(invalid, 55).is_err(), "accepted {invalid}");
    }
}

#[test]
fn bounded_atomics_in_masked_regions_return_pre_update_values() {
    check(
        "st.global.u32 [%rd5], %r3; membar.gl; atom.global.inc.u32 %r1, [%rd5], 2; ld.global.u32 %r2, [%rd5]; add.u32 %r4, %r1, %r2;",
        u32::MAX,
        &[1, 3, 2147483647, 2147483648, 42],
    );
    check(
        "st.global.u32 [%rd5], %r3; membar.cta; atom.global.dec.u32 %r1, [%rd5], 2; ld.global.u32 %r4, [%rd5];",
        u32::MAX,
        &[2, 0, 2, 2, 42],
    );
}

#[test]
fn binary32_division_and_sqrt_match_ieee_results() {
    let edge = [
        0, 1, 2, 3, 0x007fffff, 0x00800000, 0x00800001, 0x80000000, 0x80000001, 0x3f000000,
        0x3f800000, 0x3fc00000, 0x40000000, 0x40400000, 0xbf800000, 0x7f7fffff, 0x7f800000,
        0xff800000, 0x7f800001, 0xffc00001,
    ];
    let mut pairs: Vec<_> = edge
        .iter()
        .flat_map(|&x| edge.iter().map(move |&y| (x, y)))
        .collect();
    let mut random = 0xfedcba98_u32;
    let mut next = || {
        random ^= random << 13;
        random ^= random >> 17;
        random ^= random << 5;
        random
    };
    for _ in 0..600 {
        pairs.push((next(), next()));
    }
    let data: Vec<_> = pairs.iter().flat_map(|&(x, y)| [x, y]).collect();
    for op in ["div.rn.f32 %f3, %f1, %f2", "sqrt.rn.f32 %f3, %f1"] {
        let source = format!(
            r#".version 8.0
.target sm_80
.address_size 64
.visible .entry test(.param .u64 src, .param .u64 dst) {{
.reg .b64 %rd<7>; .reg .b32 %r; .reg .f32 %f<4>;
ld.param.u64 %rd1, [src];
ld.param.u64 %rd2, [dst];
mov.u32 %r, %tid.x;
mul.wide.u32 %rd3, %r, 8;
add.s64 %rd4, %rd1, %rd3;
ld.global.f32 %f1, [%rd4];
ld.global.f32 %f2, [%rd4+4];
{op};
mul.wide.u32 %rd5, %r, 4;
add.s64 %rd6, %rd2, %rd5;
st.global.f32 [%rd6], %f3;
ret;
}}"#
        );
        let expected: Vec<_> = pairs
            .iter()
            .map(|&(x, y)| {
                let (x, y) = (f32::from_bits(x), f32::from_bits(y));
                let z = if op.starts_with("div") {
                    x / y
                } else {
                    x.sqrt()
                };
                if z.is_nan() { 0x7fc00000 } else { z.to_bits() }
            })
            .collect();
        let (module, _) = parse_module_auto(&source).expect("PTX should lower");
        let case=load_case(&format!(r#"{{"block":[{},1,1],"bufs":{{"x":{{"u32":{data:?}}},"z":{{"zeros":{}}}}},"params":[{{"buf":"x"}},{{"buf":"z"}}],"check":{{"buf":"z","u32":{expected:?},"max_ulp":0}}}}"#,pairs.len(),pairs.len()*4)).expect("float fixture");
        evaluate(&module, None, &case, FloatMode::G13, OptLevel::O0, None)
            .expect("binary32 bit agreement");
    }
}

#[test]
fn float_to_int_rounding_and_saturation() {
    check(
        "mov.b32 %f0, %r3; cvt.rpi.s32.f32 %r4, %f0;",
        u32::MAX,
        &[0, 1, 0, 0, 42],
    );
    check(
        "mov.b32 %f0, 0fc0200000; cvt.rni.s32.f32 %r4, %f0;",
        u32::MAX,
        &[0xfffffffe, 0xfffffffe, 0xfffffffe, 0xfffffffe, 42],
    );
    check(
        "mov.b32 %f0, 0f7f800000; cvt.rzi.s32.f32 %r4, %f0;",
        u32::MAX,
        &[0x7fffffff, 0x7fffffff, 0x7fffffff, 0x7fffffff, 42],
    );
    check(
        "mov.b32 %f0, %r3; cvt.rmi.f32.f32 %f1, %f0; mov.b32 %r4, %f1;",
        u32::MAX,
        &[0, 0, 0x7fc00000, 0x80000000, 42],
    );
}

#[test]
fn bound_texture_sampling_clamps_and_interpolates_rgba() {
    for (op, coords, shape, filter, mode, expected) in [
        (
            "tex.a2d.v4.f32.f32",
            "1,0.5,0.5,0.0",
            vec![2, 2, 2],
            "linear",
            "normalized",
            22,
        ),
        (
            "tex.a2d.v4.f32.f32",
            "0,0.5,0.5,0.0",
            vec![2, 2, 2],
            "linear",
            "normalized",
            6,
        ),
        ("tex.1d.v4.f32.s32", "-1", vec![2], "point", "texel", 0),
        ("tex.1d.v4.u32.s32", "10", vec![2], "point", "texel", 4),
        (
            "tex.1d.v4.f32.f32",
            "0.5",
            vec![2],
            "linear",
            "normalized",
            2,
        ),
        (
            "tex.2d.v4.u32.f32",
            "1.5,0.5",
            vec![2, 2],
            "point",
            "texel",
            4,
        ),
        (
            "tex.2d.v4.f32.f32",
            "0.5,0.5",
            vec![2, 2],
            "linear",
            "normalized",
            6,
        ),
        (
            "tex.2d.v4.f32.f32",
            "-4.0,3.0",
            vec![2, 2],
            "linear",
            "texel",
            8,
        ),
        (
            "tex.3d.v4.f32.f32",
            "1.0,1.0,1.0,0.0",
            vec![2, 2, 2],
            "linear",
            "texel",
            14,
        ),
    ] {
        let unsigned = op.contains(".u32.");
        let ty = if unsigned { "u32" } else { "f32" };
        let source = format!(
            r#".version 8.7
.target sm_89
.address_size 64
.entry test(.param .u64 dst,.param .u64 tex_handle) {{
.reg .b64 %h,%out;
.reg .{ty} %r<4>;
ld.param.u64 %out,[dst];
ld.param.u64 %h,[tex_handle];
{op} {{%r0,%r1,%r2,%r3}}, [%h,{{{coords}}}];
st.global.v4.{ty} [%out], {{%r0,%r1,%r2,%r3}};
ret;
}}"#
        );
        let (module, _) = parse_module_auto(&source).expect("texture PTX");
        let text = module.to_string();
        assert!(text.contains("sample tex."));
        let parsed = text
            .parse::<kir::ir::Module>()
            .expect("sample text round trip");
        assert_eq!(parsed, module);
        let pixels: Vec<_> = (0..4 * shape.iter().product::<usize>()).collect();
        let wanted: Vec<_> = (expected..expected + 4).collect();
        let case=load_case(&format!(r#"{{"bufs":{{"tex":{{"texture":{{"shape":{shape:?},"rgba_{ty}":{pixels:?},"filter":"{filter}","coordinates":"{mode}"}}}},"z":{{"zeros":16}}}},"params":[{{"buf":"z"}},{{"buf":"tex"}}],"check":{{"buf":"z","{ty}":{wanted:?},"max_ulp":0}}}}"#)).expect("texture fixture");
        evaluate(&module, None, &case, FloatMode::G13, OptLevel::O0, None)
            .expect("texture sampling");
    }
    assert!(load_case(r#"{"bufs":{"x":{"texture":{"shape":[2],"rgba_f32":[0,0,0,0]}}}}"#).is_err());
    assert!(
        load_case(
            r#"{"bufs":{"x":{"texture":{"shape":[1],"rgba_u32":[0,0,0,0],"filter":"linear"}}}}"#
        )
        .is_err()
    );
}

#[test]
fn bitfield_and_wide_multiply_add() {
    check(
        "bfi.b32 %r4, %r3, 5, 28, 12;",
        u32::MAX,
        &[5, 0x10000005, 0xf0000005, 5, 42],
    );
    check(
        "bfind.shiftamt.u32 %r4, %r3;",
        u32::MAX,
        &[u32::MAX, 31, 1, 0, 42],
    );
    check(
        "cvt.u64.u32 %rd1, %r3; mad.lo.u64 %rd1, %rd1, 3, 4294967295; shr.u64 %rd1,%rd1,32; cvt.u32.u64 %r4,%rd1;",
        u32::MAX,
        &[0, 1, 2, 2, 42],
    );
}

#[test]
fn approximate_float_unary_operations_have_tier1_references() {
    check(
        "mov.b32 %f0, 0f40800000; rsqrt.approx.f32 %f1,%f0; mov.b32 %r4,%f1;",
        u32::MAX,
        &[0x3f000000, 0x3f000000, 0x3f000000, 0x3f000000, 42],
    );
    check(
        "mov.b32 %f0, 0f40800000; lg2.approx.f32 %f1,%f0; ex2.approx.f32 %f0,%f1; mov.b32 %r4,%f0;",
        u32::MAX,
        &[0x40800000, 0x40800000, 0x40800000, 0x40800000, 42],
    );
}

#[test]
fn private_register_storage_preserves_neighbors_and_is_lane_local() {
    check(
        r#".local .align 4 .b8 scratch[16];
        mov.u64 %rd1,scratch;
        add.u64 %rd1,%rd1,%rd3;
        st.local.u32 [%rd1],%r3;
        mov.u32 %r1, 21;
        st.local.u8 [%rd1+1],%r1;
        ld.local.u32 %r4,[%rd1];"#,
        u32::MAX,
        &[0x1500, 0x1501, 0x7fff15ff, 0x80001500, 42],
    );
}

#[test]
fn match_masks_and_backoff_use_per_lane_operands() {
    check(
        "and.b32 %r1,%r2,1; match.any.sync.b32 %r4,%r1,15; nanosleep.u32 %r3;",
        u32::MAX,
        &[5, 10, 5, 10, 42],
    );
    check(
        "mov.b32 %f0,%r3; cvt.sat.f32.f32 %f1,%f0; mov.b32 %r4,%f1;",
        u32::MAX,
        &[0, 1, 0, 0, 42],
    );
}

#[test]
fn asynchronous_copy_zero_fills_partial_and_ignored_sources() {
    check(
        r#".shared .align 16 .b8 shared_mem[32];
    mov.u32 %r2,%tid.x;
    shl.b32 %r2,%r2,2;
    cp.async.ca.shared.global [%r2+shared_mem], [%rd4], 4, 2;
    cp.async.commit_group;
    cp.async.wait_group 0;
    ld.shared.u32 %r4,[%r2+shared_mem];"#,
        u32::MAX,
        &[0, 1, 65535, 0, 42],
    );
}

#[test]
fn static_device_printf_is_observable_and_compares_both_backends() {
    let source = r#".version 8.0
.target sm_80
.address_size 64
.global .align 1 .b8 msg[4] = {37,100,10};
.entry test() {
    .local .align 4 .b8 v[4];
    .reg .b64 %h,%p;
    .reg .b32 %r;
    .param .b64 fmt;
    .param .b64 args;
    .param .b32 retval;
    mov.u64 %h,msg;
    mov.u64 %p,v;
    mov.u32 %r,%tid.x;
    st.local.u32 [v],%r;
    cvta.local.u64 %p,%p;
    st.param.b64 [fmt],%h;
    st.param.b64 [args],%p;
    call.uni (retval), vprintf, (fmt,args);
    ret;
}"#;
    let (module, _) = parse_module_auto(source).expect("constant-format vprintf");
    let case = load_case(r#"{"block":[4,1,1]}"#).expect("print case");
    let execution =
        evaluate(&module, None, &case, FloatMode::G13, OptLevel::O0, None).expect("device printf");
    assert_eq!(execution.cpu.messages, ["0\n", "1\n", "2\n", "3\n"]);
    assert!(parse_module_auto(&source.replace("37,100", "37,115")).is_err());
}

#[test]
fn warp_sync_trap_and_volatile_memory() {
    check(
        "mov.u32 %r1, 15; bar.warp.sync %r1; mov.u32 %r4,%r3;",
        u32::MAX,
        &[0, 1, 2147483647, 2147483648, 42],
    );
    check(
        "st.volatile.global.u32 [%rd5], %r3; ld.volatile.global.u32 %r4,[%rd5];",
        u32::MAX,
        &[0, 1, 2147483647, 2147483648, 42],
    );
    let (module, _) = parse_module_auto(
        ".version 8.0\n.target sm_80\n.address_size 64\n.visible .entry t() { trap; ret; }",
    )
    .expect("trap");
    let compiled =
        kir_eval::compile_for_g13(&module.kernels[0], OptLevel::O0, 1).expect("emit trap");
    assert!(compiled.silicon.contains_trap);
}

#[test]
fn repeated_cta_reductions_use_disjoint_scratch() {
    check_lanes(
        "setp.ne.u32 %p,%r2,0; bar.red.popc.u32 %r4,0,%p; bar.red.or.pred %p,0,%p; @!%p mov.u32 %r4,999;",
        u32::MAX,
        &[4, 4, 4, 4, 4],
        false,
    );
}

#[test]
fn contended_wide_atomics_preserve_carry_and_double_precision() {
    for (op, initial, expected) in [
        ("atom.global.add.u64 %old,[%ptr],1;", [u32::MAX, 0], [32, 1]),
        (
            "atom.global.add.f64 %old,[%ptr],0d3FE0000000000000;",
            [0, 0],
            [0, (16.5f64.to_bits() >> 32) as u32],
        ),
    ] {
        let source = format!(
            r#".version 8.0
.target sm_80
.address_size 64
.visible .entry t(.param .u64 dst) {{
.reg .b64 %ptr,%old;
ld.param.u64 %ptr,[dst];
{op}
ret;
}}"#
        );
        let (module, _) = parse_module_auto(&source).expect("wide add");
        let case=load_case(&format!(r#"{{"block":[33,1,1],"bufs":{{"sum":{{"u32":{initial:?}}}}},"params":[{{"buf":"sum"}}],"check":{{"buf":"sum","u32":{expected:?}}}}}"#)).expect("fixture");
        let result =
            evaluate(&module, None, &case, FloatMode::G13, OptLevel::O0, None).expect("atomic sum");
        assert!(result.metrics.silicon.requires_module_arena);
    }
}

#[test]
fn indirect_param_array_tail_and_pointer_are_both_bound() {
    let source = r#".version 8.0
.target sm_80
.address_size 64
.visible .entry t(.param .align 4 .b8 data[128],.param .u64 dst) {
.reg .b64 %ptr; .reg .b32 %x;
ld.param.u64 %ptr,[dst];
ld.param.u32 %x,[data+124];
mul.lo.u32 %x,%x,%x;
st.global.u32 [%ptr],%x;
ret;
}"#;
    let (module, _) = parse_module_auto(source).expect("array param");
    let mut bytes = [0u8; 128];
    bytes[124] = 7;
    let case=load_case(&format!(r#"{{"bufs":{{"z":{{"u32":[0]}}}},"params":[{{"bytes":{bytes:?}}},{{"buf":"z"}}],"check":{{"buf":"z","u32":[49]}}}}"#)).expect("fixture");
    evaluate(&module, None, &case, FloatMode::G13, OptLevel::O0, None).expect("indirect load");
}

#[test]
fn packed_byte_difference_accumulates_and_wraps() {
    let expected = [0u32, 1, 0x7fff_ffff, 0x8000_0000, 0xffff_ffff].map(|x| {
        x.to_le_bytes()
            .into_iter()
            .zip(0x10ff_1100u32.to_le_bytes())
            .fold(u32::MAX, |acc, (a, b)| {
                acc.wrapping_add(u32::from(a.abs_diff(b)))
            })
    });
    check_lanes(
        "vabsdiff4.u32.u32.u32.add %r4,%r3,0x10ff1100,0xffffffff;",
        u32::MAX,
        &expected,
        false,
    );
}

#[test]
fn global_atomic_f32_cas_retries_and_flushes_subnormal_inputs() {
    let source = r#".version 8.0
.target sm_80
.address_size 64
.visible .entry t(.param .u64 dst) {
.reg .b64 %ptr;
.reg .f32 %old;
ld.param.u64 %ptr,[dst];
atom.global.add.f32 %old,[%ptr],0f3f000000;
atom.global.add.f32 %old,[%ptr+4],0f00000001;
ret;
}"#;
    let (module, _) = parse_module_auto(source).expect("f32 atomic");
    let case=load_case(r#"{"block":[33,1,1],"bufs":{"x":{"u32":[0,1]}},"params":[{"buf":"x"}],"check":{"buf":"x","f32":[16.5,0]}}"#).expect("fixture");
    evaluate(
        &module,
        None,
        &case,
        FloatMode::G13,
        OptLevel::O2 { unroll_factor: 4 },
        None,
    )
    .expect("sum");
}

#[test]
fn wide_division_handles_signs_remainders_and_zero() {
    check_lanes(
        "cvt.u64.u32 %rd1,%r3; shl.b64 %rd1,%rd1,32; div.u64 %rd1,%rd1,4294967297; cvt.u32.u64 %r4,%rd1;",
        0,
        &[0, 0, 2147483646, 2147483647, 4294967294],
        false,
    );
    check_lanes(
        "cvt.s64.s32 %rd1,%r3; rem.s64 %rd1,%rd1,3; cvt.u32.u64 %r4,%rd1;",
        0,
        &[0, 1, 1, 4294967294, 4294967295],
        false,
    );
    check_lanes(
        "cvt.u64.u32 %rd1,%r3; div.u64 %rd1,%rd1,0; cvt.u32.u64 %r4,%rd1;",
        0,
        &[u32::MAX; 5],
        false,
    );
}

#[test]
fn fft_rotation_coefficients_match_rounded_sine_and_cosine() {
    // These rotations feed cancellation-sensitive complex products. Compare
    // both signs and the adjacent binary32 values around pi/2 and pi.
    let mut angles: Vec<_> = (0..=8)
        .map(|i| i as f32 * std::f32::consts::FRAC_PI_8)
        .collect();
    for x in [std::f32::consts::FRAC_PI_2, std::f32::consts::PI] {
        angles.extend([x.next_down(), x.next_up()]);
    }
    let inputs: Vec<_> = angles.iter().flat_map(|&x| [x, -x]).collect();
    let bits: Vec<_> = inputs.iter().map(|x| x.to_bits()).collect();
    for op in ["sin", "cos"] {
        let ptx = format!(
            r#".version 8.0
.target sm_80
.address_size 64
.visible .entry t(.param .u64 src, .param .u64 dst) {{
.reg .b64 %rd<6>; .reg .b32 %r; .reg .f32 %f<3>;
ld.param.u64 %rd1,[src];
ld.param.u64 %rd2,[dst];
mov.u32 %r,%tid.x;
mul.wide.u32 %rd3,%r,4;
add.s64 %rd4,%rd1,%rd3;
add.s64 %rd5,%rd2,%rd3;
ld.global.f32 %f1,[%rd4];
{op}.approx.f32 %f2,%f1;
st.global.f32 [%rd5],%f2;
ret;
}}"#
        );
        let expected: Vec<_> = inputs
            .iter()
            .map(|&x| {
                let x = f64::from(x);
                ((if op == "sin" { x.sin() } else { x.cos() }) as f32).to_bits()
            })
            .collect();
        let (module, _) = parse_module_auto(&ptx).expect("PTX rotation");
        let case = load_case(&format!(
            r#"{{"block":[{},1,1],"bufs":{{"x":{{"u32":{bits:?}}},"z":{{"zeros":{}}}}},
            "params":[{{"buf":"x"}},{{"buf":"z"}}],"check":{{"buf":"z","u32":{expected:?}}}}}"#,
            inputs.len(),
            inputs.len() * 4
        ))
        .expect("rotation case");
        for opt in [OptLevel::O0, OptLevel::O2 { unroll_factor: 4 }] {
            evaluate(&module, None, &case, FloatMode::G13, opt, None).expect("bitwise rotation");
        }
    }
}

#[test]
fn trigonometry_reduces_large_inputs_and_add_rz_preserves_gradual_underflow() {
    let edge = [
        0u32, 1, 0x80000000, 0x807fffff, 0x00800000, 0x3f000000, 0xbf800000, 0x3fc90fdb,
        0x40490fdb, 0x7f7fffff, 0xff7fffff, 0x7f800000, 0xff800000, 0x7fc01234,
    ];
    let mut pairs: Vec<_> = edge
        .iter()
        .flat_map(|&x| edge.iter().map(move |&y| (x, y)))
        .collect();
    let mut state = 12345u32;
    let mut next = || {
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        state
    };
    for _ in 0..800 {
        pairs.push((next(), next()));
    }
    let data: Vec<_> = pairs.iter().flat_map(|&(x, y)| [x, y]).collect();
    for op in [
        "sin.approx.f32 %f3,%f1",
        "cos.approx.f32 %f3,%f1",
        "add.rz.f32 %f3,%f1,%f2",
    ] {
        let source = format!(
            r#".version 8.0
.target sm_80
.address_size 64
.visible .entry t(.param .u64 src, .param .u64 dst) {{
.reg .b64 %rd<7>; .reg .b32 %r; .reg .f32 %f<4>;
ld.param.u64 %rd1,[src];
ld.param.u64 %rd2,[dst];
mov.u32 %r,%tid.x;
mul.wide.u32 %rd3,%r,8;
add.s64 %rd4,%rd1,%rd3;
ld.global.f32 %f1,[%rd4];
ld.global.f32 %f2,[%rd4+4];
{op};
mul.wide.u32 %rd5,%r,4;
add.s64 %rd6,%rd2,%rd5;
st.global.f32 [%rd6],%f3;
ret;
}}"#
        );
        let (module, _) = parse_module_auto(&source).expect("floating point");
        let case = if op.starts_with("add") {
            load_case(&format!(r#"{{"block":[{},1,1],"bufs":{{"x":{{"u32":{data:?}}},"z":{{"zeros":{}}}}},"params":[{{"buf":"x"}},{{"buf":"z"}}]}}"#,pairs.len(),pairs.len()*4))
        }else{
            let finite:Vec<_>=pairs.iter().map(|&(x,_)|f32::from_bits(x)).filter(|x|x.is_normal() || *x==0.0).collect();
            let input:Vec<_>=finite.iter().flat_map(|x|[x.to_bits(),0]).collect();
            let expected:Vec<_>=finite.iter().map(|&x|{
                let x=f64::from(x);
                (if op.starts_with("sin"){x.sin()}else{x.cos()}) as f32
            }).collect();
            load_case(&format!(r#"{{"block":[{},1,1],"bufs":{{"x":{{"u32":{input:?}}},"z":{{"zeros":{}}}}},"params":[{{"buf":"x"}},{{"buf":"z"}}],"check":{{"buf":"z","f32":{expected:?},"max_ulp":3}}}}"#,finite.len(),finite.len()*4))
        }.expect("fixture");
        for opt in [OptLevel::O0, OptLevel::O2 { unroll_factor: 4 }] {
            evaluate(&module, None, &case, FloatMode::G13, opt, None)
                .expect("reference agreement for both optimization levels");
        }
    }
}

#[test]
fn isolated_trap_poison_is_sticky_and_suppresses_later_stores() {
    use agx_iogpu::transport::ModuleArena;
    let (module, _) = parse_module_auto(
        r#".version 8.0
.target sm_80
.address_size 64
.visible .entry t(.param .u64 dst) {
.reg .b64 %ptr;
.reg .b32 %x;
ld.param.u64 %ptr,[dst];
mov.u32 %x,7;
trap;
st.global.u32 [%ptr],%x;
ret;
}"#,
    )
    .expect("trap kernel");
    let kernel = &module.kernels[0];
    let compiled = agx_codegen::lower_isolated_to_silicon_bundle(kernel, Default::default())
        .expect("checked fault");
    assert!(!compiled.silicon.contains_trap && compiled.silicon.requires_module_arena);
    let mut arena = ModuleArena::pack(vec![], &[], &[0; 252], vec![0; 8], false);
    let (fields, offsets) = arena.fields();
    let launch = kir_eval::Launch {
        block: [4, 1, 1],
        ..Default::default()
    };
    let t = &compiled.tier1;
    let uniforms =
        kir_runtime::g13::uniforms_for_launch(fields, t.uniform_regs, t.ntid_uniform_base, launch)
            .expect("bind");
    let output = kir_runtime::g13::simulate(
        &t.binary,
        launch,
        0,
        &uniforms,
        offsets,
        arena.image().to_vec(),
    )
    .expect("simulation");
    assert_eq!(&output[..252], &[0; 252]);
    assert_eq!(&output[504..512], &[1, 0, 0, 0, 0, 0, 0, 0]);
    assert!(
        arena
            .record_simulation(&output)
            .expect_err("trap")
            .contains("trap")
    );
    assert!(arena.output(&output).is_err());
}

#[test]
fn isolated_system_scope_requires_private_memory_and_keeps_raw_rejection() {
    let (module, _) = parse_module_auto(
        r#".version 8.0
.target sm_80
.address_size 64
.visible .entry t(.param .u64 dst) {
.reg .b64 %ptr;
.reg .b32 %x;
ld.param.u64 %ptr,[dst];
fence.sc.sys;
atom.global.acquire.sys.add.u32 %x,[%ptr],1;
ret;
}"#,
    )
    .expect("system scope");
    assert!(
        agx_codegen::lower_kir_to_silicon_bundle(&module.kernels[0], Default::default()).is_err()
    );
    let case=load_case(r#"{"block":[32,1,1],"grid":[2,1,1],"bufs":{"x":{"zeros":4}},"params":[{"buf":"x"}],"check":{"buf":"x","u32":[64]}}"#).expect("case");
    let result = evaluate(
        &module,
        None,
        &case,
        FloatMode::G13,
        OptLevel::O2 { unroll_factor: 4 },
        None,
    )
    .expect("private system atomics");
    assert!(result.metrics.silicon.requires_module_arena);
}

#[test]
fn half_and_directed_fma_match_exact_reference_for_subnormals_and_midpoints() {
    let edge = [
        0u32, 1, 0x3ff, 0x400, 0x3bff, 0x3c00, 0x3c01, 0x4000, 0x7bff, 0x7c00, 0x7e01, 0x8000,
        0xbc00, 0xfc00,
    ];
    let mut random = 12345u32;
    let mut next = || {
        random = random.wrapping_mul(1664525).wrapping_add(1013904223);
        random
    };
    let mut data = Vec::new();
    for i in 0..1024 {
        for j in [i, i / edge.len(), i / (edge.len() * edge.len())] {
            let r = next();
            data.push(if i < 512 {
                r & 0xffff0000 | edge[j % edge.len()]
            } else {
                r
            });
        }
    }
    for op in [
        "fma.rm.f32 %r4,%r1,%r2,%r3",
        "fma.rn.f16x2 %r4,%r1,%r2,%r3",
        "add.f16x2 %r4,%r1,%r2",
        "mul.f16x2 %r4,%r1,%r2",
        "cvt.rn.f16.f32 %h,%r1; cvt.f32.f16 %r4,%h",
    ] {
        let ptx = format!(
            r#".version 8.0
.target sm_80
.address_size 64
.visible .entry t(.param .u64 a,.param .u64 z) {{
.reg .b64 %rd<5>; .reg .b32 %r<5>; .reg .b16 %h;
ld.param.u64 %rd1,[a];
ld.param.u64 %rd2,[z];
mov.u32 %r0,%tid.x;
mul.wide.u32 %rd3,%r0,12;
add.u64 %rd1,%rd1,%rd3;
ld.global.u32 %r1,[%rd1];
ld.global.u32 %r2,[%rd1+4];
ld.global.u32 %r3,[%rd1+8];
{op};
mul.wide.u32 %rd3,%r0,4;
add.u64 %rd2,%rd2,%rd3;
st.global.u32 [%rd2],%r4;
ret;
}}"#
        );
        let (module, _) = parse_module_auto(&ptx).expect("half ops");
        let case=load_case(&format!(r#"{{"block":[1024,1,1],"bufs":{{"a":{{"u32":{data:?}}},"z":{{"zeros":4096}}}},"params":[{{"buf":"a"}},{{"buf":"z"}}]}}"#)).expect("fixture");
        for opt in [OptLevel::O0, OptLevel::O2 { unroll_factor: 4 }] {
            let result = evaluate(&module, None, &case, FloatMode::G13, opt, None);
            assert!(result.is_ok(), "{op} {opt:?}: {result:?}");
        }
    }
}
#[test]
fn private_spilled_storage_preserves_neighbors_and_is_lane_local() {
    check(
        r#".local .align 4 .b8 scratch[1024];
        mov.u64 %rd1,scratch;
        add.u64 %rd1,%rd1,%rd3;
        st.local.u32 [%rd1],%r3;
        mov.u32 %r1, 21;
        st.local.u8 [%rd1+1],%r1;
        ld.local.u32 %r4,[%rd1];"#,
        u32::MAX,
        &[0x1500, 0x1501, 0x7fff15ff, 0x80001500, 42],
    );
}

#[test]
fn oversized_cta_storage_is_private_across_groups_and_survives_reductions() {
    let source = r#".version 8.0
.target sm_80
.address_size 64
.visible .entry t(.param .u64 dst) {
    .shared .align 4 .b8 buf[34304];
    .reg .b64 %ptr,%offset;
    .reg .b32 %tid,%cta,%old,%n,%sum;
    .reg .pred %p;
    mov.u32 %tid,%tid.x;
    mov.u32 %cta,%ctaid.y;
    add.u32 %n,%cta,1;
    atom.shared.add.u32 %old,[buf+34000],%n;
    setp.ne.u32 %p,%tid,0;
    bar.red.popc.u32 %n,0,%p;
    ld.shared.u32 %sum,[buf+34000];
    @%p bra DONE;
    add.u32 %sum,%sum,%n;
    ld.param.u64 %ptr,[dst];
    mul.wide.u32 %offset,%cta,4;
    add.u64 %ptr,%ptr,%offset;
    st.global.u32 [%ptr],%sum;
DONE:
    ret;
}"#;
    let (module, _) = parse_module_auto(source).expect("large CTA");
    let case=load_case(r#"{"grid":[1,2,1],"block":[32,1,1],"bufs":{"z":{"zeros":8}},"params":[{"buf":"z"}],"check":{"buf":"z","u32":[63,95]}}"#).expect("two groups");
    for opt in [OptLevel::O0, OptLevel::O2 { unroll_factor: 4 }] {
        evaluate(&module, None, &case, FloatMode::G13, opt, None).expect("large CTA per group");
    }
}

#[test]
fn repeated_wmma_in_spilled_block_round_trips_and_rejects_partial_warps() {
    // All three matrix calls share a contraction body. The second and third
    // calls consume the previous result, including a scalar edit in between.
    let src = r#".version 8.0
.target sm_80
.address_size 64
.visible .entry t(.param .u64 a,.param .u64 b,.param .u64 out) {
    .reg .b64 %ptr,%left,%right;
    .reg .f64 %x,%y,%lo,%hi;
    .shared .align 32 .b8 tmp[512];
    ld.param.u64 %left,[a];
    ld.param.u64 %right,[b];
    ld.param.u64 %ptr,[out];
    wmma.load.a.sync.aligned.row.m8n8k4.global.f64 {%x},[%left],4;
    wmma.load.b.sync.aligned.col.m8n8k4.global.f64 {%y},[%right],4;
    mov.f64 %lo,0d0000000000000000;
    mov.f64 %hi,0d0000000000000000;
    wmma.mma.sync.aligned.row.col.m8n8k4.f64.f64.f64.f64.rn {%lo,%hi},{%x},{%y},{%lo,%hi};
    add.f64 %lo,%lo,0d3FF0000000000000;
    wmma.mma.sync.aligned.row.col.m8n8k4.f64.f64.f64.f64.rn {%lo,%hi},{%x},{%y},{%lo,%hi};
    wmma.mma.sync.aligned.row.col.m8n8k4.f64.f64.f64.f64.rn {%lo,%hi},{%x},{%y},{%lo,%hi};
    wmma.store.d.sync.aligned.row.m8n8k4.shared.f64 [tmp],{%lo,%hi},8;
    bar.sync 0;
    wmma.load.c.sync.aligned.row.m8n8k4.shared.f64 {%lo,%hi},[tmp],8;
    wmma.store.d.sync.aligned.row.m8n8k4.global.f64 [%ptr],{%lo,%hi},8;
    ret;
}"#;
    let (module, _) = parse_module_auto(src).expect("WMMA");
    assert_eq!(module, module.to_string().parse().expect("round trip"));
    let bits = |n: u32| {
        let v = f64::from(n).to_bits();
        [v as u32, (v >> 32) as u32]
    };
    let a = (0..32).flat_map(|i| bits(i + 1)).collect::<Vec<_>>();
    let b = (0..32).flat_map(|i| bits(32 - i)).collect::<Vec<_>>();
    let z = (0..64)
        .flat_map(|idx| {
            let (r, c) = (idx / 8, idx % 8);
            let dot = (0..4)
                .map(|k| (4 * r + k + 1) * (32 - 4 * c - k))
                .sum::<u32>();
            bits(3 * dot + u32::from(c % 2 == 0))
        })
        .collect::<Vec<_>>();
    let case = |n| {
        load_case(&format!(r#"{{"block":[{n},1,1],"bufs":{{"a":{{"u32":{a:?}}},"b":{{"u32":{b:?}}},"z":{{"zeros":512}}}},"params":[{{"buf":"a"}},{{"buf":"b"}},{{"buf":"z"}}],"check":{{"buf":"z","u32":{z:?}}}}}"#)).expect("fixture")
    };
    for opt in [OptLevel::O0, OptLevel::O2 { unroll_factor: 4 }] {
        evaluate(&module, None, &case(32), FloatMode::G13, opt, None)
            .expect("outlined matrix products");
        assert!(evaluate(&module, None, &case(31), FloatMode::G13, opt, None).is_err());
    }

    // Adjacent rows use the exact integer shortcut and the software fallback
    // in the same warp. Preserve fractional low bits, signs, and sums that
    // cross the 2^20 accumulator limit or need more than binary32 precision.
    let values = [
        1.0_f64,
        1023.0,
        1024.0,
        -1.0,
        1.0 + f64::EPSILON,
        1.5,
        0.0,
        16777217.0,
    ];
    let words = |v: f64| {
        let w = v.to_bits();
        [w as u32, (w >> 32) as u32]
    };
    let a = values
        .iter()
        .flat_map(|&v| words(v).repeat(4))
        .collect::<Vec<_>>();
    let b = words(1023.0).repeat(32);
    let z = (0..64)
        .flat_map(|i| {
            let value = values[i / 8];
            let mut acc = 0.0;
            for step in 0..12 {
                acc = value.mul_add(1023.0, acc);
                if step == 3 && i % 2 == 0 {
                    acc += 1.0;
                }
            }
            words(acc)
        })
        .collect::<Vec<_>>();
    let mixed = load_case(&format!(r#"{{"block":[32,1,1],"bufs":{{"a":{{"u32":{a:?}}},"b":{{"u32":{b:?}}},"z":{{"zeros":512}}}},"params":[{{"buf":"a"}},{{"buf":"b"}},{{"buf":"z"}}],"check":{{"buf":"z","u32":{z:?}}}}}"#)).expect("mixed fixture");
    evaluate(
        &module,
        None,
        &mixed,
        FloatMode::G13,
        OptLevel::O2 { unroll_factor: 4 },
        None,
    )
    .expect("mixed fast and full precision lanes");
}

#[test]
fn linked_barrier_tokens_survive_phase_wrap() {
    check_lanes(
        r#"
        .shared .align 8 .b8 b[8];
        setp.ne.u32 %p,%r2,0;
        @%p bra READY;
        mbarrier.init.shared.b64 [b],5;
READY:
        bar.sync 0;
        mbarrier.arrive.shared.b64 %rd1,[b];
        bar.sync 0;
        mbarrier.test_wait.shared.b64 %p,[b],%rd1;
        selp.u32 %r4,1,0,%p;
        bar.sync 0;
        mbarrier.arrive.shared.b64 %rd1,[b];
        bar.sync 0;
        mbarrier.test_wait.shared.b64 %p,[b],%rd1;
        selp.u32 %r3,2,0,%p;
        add.u32 %r4,%r4,%r3;
        mbarrier.test_wait.parity.shared.b64 %p,[b],1;
        selp.u32 %r3,4,0,%p;
        add.u32 %r4,%r4,%r3;
        bar.sync 0;
        setp.eq.u32 %p,%r2,0;
        @%p mbarrier.inval.shared.b64 [b];"#,
        0,
        &[7; 5],
        false,
    );
}

fn linked_case(source: &str, case: &str, trap: bool) {
    let (module, _) = parse_module_auto(source).expect("linked PTX");
    let case = load_case(case).expect("valid case");
    for opt in [OptLevel::O0, OptLevel::O2 { unroll_factor: 4 }] {
        let result = evaluate(&module, None, &case, FloatMode::G13, opt, None);
        if trap {
            let err = result.expect_err("expected trap");
            assert!(err.to_string().to_lowercase().contains("trap"), "{err}");
        } else {
            result.expect("linked CPU and simulator output");
        }
    }
}

#[test]
fn linked_handles_resolve_data_and_reject_wrong_signatures() {
    let source = r#".version 8.0
.target sm_80
.address_size 64
.func other(.param .b64 v){ ret; }
.func (.param .b32 r) twice(.param .b32 v){
.reg .b32 %x;
ld.param.u32 %x,[v]; add.u32 %x,%x,%x; st.param.b32 [r],%x; ret;
}
.global .align 8 .u64 table[1]={twice};
.entry t(.param .u64 out){
.reg .b64 %ptr,%fn,%id; .reg .b32 %x;
ld.param.u64 %ptr,[out]; ld.global.u64 %fn,[table];
mov.u64 %id,twice;
st.global.u64 [%ptr+8],%id;
{ .param .b32 arg; .param .b32 res;
st.param.b32 [arg],21;
proto: .callprototype (.param .b32 _) _ (.param .b32 _);
call (res),%fn,(arg),proto;
ld.param.b32 %x,[res]; }
st.global.u32 [%ptr],%x; ret;
}"#;
    let case = r#"{"bufs":{"z":{"zeros":16}},"params":[{"buf":"z"}],"check":{"buf":"z","u32":[42,0,2,0]}}"#;
    linked_case(source, case, false);
    linked_case(&source.replace("{twice}", "{other}"), case, true);
    linked_case(&source.replace("{twice}", "{0}"), case, true);
}

#[test]
fn linked_recursive_stack_restores_live_values_and_traps_on_overflow() {
    let source = r#".version 8.0
.target sm_80
.address_size 64
.func accum(.param .b64 addr,.param .b32 n){
    .reg .b64 %ptr; .reg .b32 %v,%d; .reg .pred %p;
    ld.param.u64 %ptr,[addr]; ld.param.u32 %v,[n];
    setp.eq.u32 %p,%v,0; @%p bra FIN;
    sub.u32 %d,%v,1;
    { .param .b64 a; .param .b32 b;
      st.param.b64 [a],%ptr; st.param.b32 [b],%d;
      call.uni accum,(a,b); }
    ld.global.u32 %d,[%ptr]; add.u32 %d,%d,%v; st.global.u32 [%ptr],%d;
FIN: ret;
}
.entry t(.param .u64 out){
    .reg .b64 %ptr; ld.param.u64 %ptr,[out];
    { .param .b64 a; .param .b32 b;
      st.param.b64 [a],%ptr; st.param.b32 [b],128;
      call.uni accum,(a,b); }
    ret;
}"#;
    let case =
        r#"{"bufs":{"z":{"zeros":4}},"params":[{"buf":"z"}],"check":{"buf":"z","u32":[8256]}}"#;
    linked_case(source, case, false);
    linked_case(&source.replace("[b],128", "[b],129"), case, true);
}

#[test]
fn linked_heap_reuses_slots_and_checks_size_alignment_and_ownership() {
    let source = r#".version 8.0
.target sm_80
.address_size 64
.entry t(.param .u64 out){
    .reg .b64 %ptr,%p;
    .param .b64 size; .param .b64 result; .param .b64 a;
    ld.param.u64 %ptr,[out];
    st.param.b64 [size],65536;
    call.uni (result),malloc,(size);
    ld.param.b64 %p,[result];
    st.global.u64 [%ptr],%p;
    st.param.b64 [a],%p;
    call.uni free,(a);
    call.uni (result),malloc,(size);
    ld.param.b64 %p,[result];
    st.global.u64 [%ptr+8],%p;
    ret;
}"#;
    let case = r#"{"bufs":{"z":{"zeros":16}},"params":[{"buf":"z"}],"check":{"buf":"z","u32":[64,0,64,0]},"check_globals":{"__kir_heap":{"zeros":1048640,"u32_at":{"0":1}}}}"#;
    linked_case(source, case, false);
    for bad in [
        source.replace("65536", "65537"),
        source.replace("[a],%p", "[a],65"),
        source.replace("[a],%p", "[a],1048640"),
        source.replace(
            "call.uni free,(a);",
            "call.uni free,(a); call.uni free,(a);",
        ),
    ] {
        linked_case(&bad, case, true);
    }
    linked_case(source,&case.replace("\"bufs\"",r#""globals":{"__kir_heap":{"zeros":1048640,"u32_at":{"0":1,"1":1,"2":1,"3":1,"4":1,"5":1,"6":1,"7":1,"8":1,"9":1,"10":1,"11":1,"12":1,"13":1,"14":1,"15":1}}},"bufs""#),true);
}

#[test]
fn logical_width_projects_an_independent_cta_only() {
    let source = r#".version 8.0
.target sm_80
.address_size 64
.entry test(.param .u64 out){
    .reg .b64 %ptr; .reg .b32 %width,%index;
    ld.param.u64 %ptr,[out];
    mov.u32 %width,%nctaid.x;
    mov.u32 %index,%ctaid.x;
    add.u32 %index,%index,%width;
    st.global.u32 [%ptr],%index;
    ret;
}"#;
    let case = r#"{"logical_grid_x":1024,"params":[{"buf":"a"}],"bufs":{"a":{"zeros":4}},"check":{"buf":"a","u32":[1024]}}"#;
    linked_case(source, case, false);
    for invalid in [
        case.replacen('{', r#"{"grid":[2,1,1],"#, 1),
        case.replacen('{', r#"{"grid_sync":"a","#, 1),
        case.replace("1024", "1"),
        case.replace("1024", "2147483648"),
    ] {
        assert!(matches!(load_case(&invalid), Err(msg) if msg.contains("logical_grid_x")));
    }
    let (module, _) = parse_module_auto(&source.replace("%nctaid.x", "%ntid.x")).expect("PTX");
    let input = load_case(case).expect("case");
    let err = evaluate(&module, None, &input, FloatMode::G13, OptLevel::O0, None)
        .expect_err("missing grid width");
    assert!(err.to_string().contains("grid-width"), "{err}");
}

#[test]
fn linked_grid_sync_binds_a_nonzero_single_cta_buffer() {
    let source = r#".version 8.0
.target sm_80
.address_size 64
.entry test(.param .u64 out){
    .reg .b64 %ptr; .reg .b32 %hi,%lo;
    ld.param.u64 %ptr,[out];
    mov.u32 %hi,%envreg1;
    mov.u32 %lo,%envreg2;
    .reg .b64 %addr;
    mov.b64 %addr,{%lo,%hi};
    st.global.u64 [%ptr],%addr;
    ret;
}"#;
    let case = r#"{"grid_sync":"sync","params":[{"buf":"a"}],"bufs":{"a":{"zeros":8},"sync":{"zeros":8}},"check":{"buf":"a","u32":[256,0]}}"#;
    linked_case(source, case, false);
    let (module, _) = parse_module_auto(source).expect("environment registers");
    for invalid in [
        case.replacen('{', r#"{"grid":[2,1,1],"#, 1),
        case.replace(r#""grid_sync":"sync""#, r#""grid_sync":"a""#),
        case.replace(r#""sync":{"zeros":8}"#, r#""sync":{"u32":[1,0]}"#),
        case.replace(r#""sync":{"zeros":8}"#, r#""sync":{"zeros":4}"#),
    ] {
        let input = load_case(&invalid).expect("valid JSON");
        let err = evaluate(&module, None, &input, FloatMode::G13, OptLevel::O0, None)
            .expect_err("invalid binding");
        assert!(err.to_string().contains("grid_sync"), "{err}");
    }
}

#[test]
fn inactive_shuffle_source_uses_the_callers_value_in_a_partial_warp() {
    // The pinned subwarp reductions add this result unconditionally. When
    // the PTX source is absent our deterministic fallback doubles the input.
    check_lanes(
        r#"
        shfl.sync.down.b32 %r4|%p,%r3,16,31,31;
        add.u32 %r4,%r4,%r3;
        "#,
        0,
        &[0, 2, 0xffff_fffe, 0, 0xffff_fffe],
        false,
    );
}

#[test]
fn explicit_shared_initialization_clears_the_launched_tile() {
    let (module, _) = parse_module_auto(
        r#"
.version 8.0
.target sm_80
.address_size 64
.extern .shared .align 4 .b8 tile[];
.visible .entry test(.param .u64 dst) {
    .reg .b64 %rd;
    .reg .b32 %v, %t;
    .reg .pred %p;
    mov.u32 %t, %tid.x;
    setp.ne.u32 %p, %t, 0;
    @%p bra EXIT;
    ld.shared.u32 %v, [tile+124];
    ld.param.u64 %rd, [dst];
    st.global.u32 [%rd], %v;
EXIT:
    ret;
}
"#,
    )
    .expect("shared PTX");
    let case = |block: &str, bytes: usize, clear: &str| {
        load_case(&format!(
            r#"{{"block":[{block}],"dynamic_shared":{bytes},"zero_shared":{clear},
        "bufs":{{"z":{{"u32":[17]}}}},"params":[{{"buf":"z"}}],"check":{{"buf":"z","u32":[0]}}}}"#
        ))
    };
    assert!(case("1,1,1", 128, "1").is_err());
    let run = |block, bytes, clear| {
        evaluate(
            &module,
            None,
            &case(block, bytes, clear).expect("case"),
            FloatMode::G13,
            OptLevel::O0,
            None,
        )
    };
    for block in ["1,1,1", "16,1,1", "64,1,1"] {
        let eval = run(block, 128, "true").expect("shared init");
        assert!(eval.simulation.ok);
        let code = agx_codegen::decode_program(&eval.metrics.tier1_binary.code).expect("decode");
        let store = code
            .iter()
            .position(|op| matches!(op, agx_codegen::AgxInst::LocalStore { .. }))
            .expect("clear store");
        let sync = code
            .iter()
            .position(|op| matches!(op, agx_codegen::AgxInst::ThreadgroupBarrier))
            .expect("init barrier");
        let load = code
            .iter()
            .position(|op| matches!(op, agx_codegen::AgxInst::LocalLoad { .. }))
            .expect("shared load");
        assert!(store < sync && sync < load);
        assert_ne!(
            eval.metrics.code_hash,
            run(block, 128, "false").expect("default").metrics.code_hash
        );
    }
    for bytes in [129, 32772] {
        let err = run("1,1,1", bytes, "true").expect_err("invalid storage");
        assert!(err.to_string().contains("zero_shared"), "{err}");
    }
}

#[test]
fn zero_down_distinguishes_absent_lanes_from_out_of_segment_reads() {
    let source = r#".version 8.0
.target sm_80
.address_size 64
.visible .entry test(.param .u64 dst) {
    .reg .b64 %rd<4>;
    .reg .b32 %r<4>;
    .reg .pred %p;
    ld.param.u64 %rd1,[dst];
    mov.u32 %r1,%tid.x;
    add.u32 %r2,%r1,7;
    shfl.sync.down.b32 %r3|%p,%r2,1,31,31;
    selp.u32 %r3,%r3,77,%p;
    mul.wide.u32 %rd2,%r1,4;
    add.s64 %rd3,%rd1,%rd2;
    st.global.u32 [%rd3],%r3;
    ret;
}"#;
    assert!(parse_module_auto(&source.replace(".down.", ".down_zero.")).is_err());
    let json = r#"{"block":[5,1,1],"bufs":{"z":{"u32_fill":[99,5]}},"params":[{"buf":"z"}],
        "inactive_shuffle_down":"zero","check":{"buf":"z","u32":[8,9,10,11,0]}}"#;
    assert!(load_case(&json.replace("\"zero\"", "\"invalid\"")).is_err());
    for (control, pred, last) in [(31, true, 0), (4, true, 77), (4, false, 11)] {
        let mut ptx = source.replace(",1,31,31;", &format!(",1,{control},31;"));
        if !pred {
            ptx = ptx.replace("selp.u32 %r3,%r3,77,%p;", "");
        }
        let (module, _) = parse_module_auto(&ptx).expect("PTX should lower");
        let case = load_case(&json.replace("11,0]", &format!("11,{last}]"))).expect("case");
        for opt in [OptLevel::O0, OptLevel::O2 { unroll_factor: 4 }] {
            evaluate(&module, None, &case, FloatMode::G13, opt, None)
                .expect("lane mask, segment predicate and value");
        }
    }
}

#[test]
fn o3_recycles_fp64_scratch_only_when_a_full_group_would_not_fit() {
    use agx_codegen::opt::{FpPolicy, ScoreboardPolicy};
    use agx_codegen::{LowerConfig, lower_isolated_for_launch, lower_isolated_to_silicon_bundle};
    let src = r#".version 8.0
.target sm_80
.address_size 64
.visible .entry t(.param .u64 out) {
    .reg .b64 %ptr,%offset;
    .reg .b32 %tid;
    .reg .f64 %x,%y;
    ld.param.u64 %ptr,[out];
    mov.u32 %tid,%tid.x;
    mul.wide.u32 %offset,%tid,8;
    add.u64 %ptr,%ptr,%offset;
    ld.global.f64 %x,[%ptr];
    add.f64 %y,%x,0d3FF0000000000000;
    st.global.f64 [%ptr],%y;
    ret;
}"#;
    let (module, _) = parse_module_auto(src).expect("FP64 add");
    let kernel = &module.kernels[0];
    let opt = OptLevel::O3 {
        schedule: None,
        fp_policy: FpPolicy::Strict,
        scoreboard: ScoreboardPolicy::RoundRobin,
    };
    for opt_level in [OptLevel::O2 { unroll_factor: 4 }, opt] {
        let config = LowerConfig {
            opt_level,
            ..Default::default()
        };
        let original = lower_isolated_to_silicon_bundle(kernel, config).expect("baseline");
        let threads = if opt_level == opt { 512 } else { 1024 };
        assert_eq!(
            lower_isolated_for_launch(kernel, config, 0, threads).expect("unchanged"),
            original
        );
        assert!(original.silicon.reg_groups > 13);
    }
    let words = |bias: f64| {
        (0..1024)
            .flat_map(|i| {
                let bits = (f64::from(i) * 0.25 - 128.0 + bias).to_bits();
                [bits as u32, (bits >> 32) as u32]
            })
            .collect::<Vec<_>>()
    };
    let case = load_case(&format!(
        r#"{{"block":[1024,1,1],"bufs":{{"z":{{"u32":{:?}}}}},"params":[{{"buf":"z"}}],
        "check":{{"buf":"z","u32":{:?},"max_ulp":0}}}}"#,
        words(0.0),
        words(1.0)
    ))
    .expect("one full group");
    let result =
        evaluate(&module, None, &case, FloatMode::G13, opt, None).expect("FP64 simulation");
    assert!(result.metrics.silicon.reg_groups <= 13);
    assert_eq!(result.metrics.silicon.scratch_stride, 0);
}

#[test]
fn strict_exp2_preserves_gradual_underflow_and_option_operands() {
    use agx_codegen::{FpPolicy, OptTune};

    let source = r#".version 8.0
.target sm_80
.address_size 64
.visible .entry exp(.param .u64 src, .param .u64 dst) {
    .reg .b64 %rd<5>; .reg .b32 %r; .reg .f32 %f<2>;
    ld.param.u64 %rd1,[src];
    ld.param.u64 %rd2,[dst];
    mov.u32 %r,%tid.x;
    mul.wide.u32 %rd3,%r,4;
    add.u64 %rd1,%rd1,%rd3;
    add.u64 %rd2,%rd2,%rd3;
    ld.global.f32 %f0,[%rd1];
    ex2.approx.f32 %f1,%f0;
    st.global.f32 [%rd2],%f1;
    ret;
}"#;
    let (module, _) = parse_module_auto(source).expect("ex2 PTX");
    let mut inputs = vec![
        0xc00e6604,
        0xbf9ccc08,
        0xbd8f8e86,
        0xbf88f8e8,
        0,
        0x80000000,
        1,
        0x80000001,
        0xff800000,
        0x7f800000,
        0x7fc00000,
        128f32.to_bits() - 1,
        (-150f32).to_bits() - 1,
    ];
    inputs.extend((-151..=129).map(|n| (n as f32).to_bits()));
    let output: Vec<_> = inputs
        .iter()
        .map(|&v| {
            let x = f32::from_bits(v);
            (f64::from(x).exp2() as f32).to_bits()
        })
        .collect();
    let case = load_case(&format!(
        r#"{{"block":[{},1,1],"bufs":{{"x":{{"u32":{inputs:?}}},"z":{{"zeros":{}}}}},
        "params":[{{"buf":"x"}},{{"buf":"z"}}],"check":{{"buf":"z","u32":{output:?}}}}}"#,
        inputs.len(),
        inputs.len() * 4
    ))
    .expect("ex2 inputs");
    let policy = FpPolicy::StrictExp2;
    assert!(!policy.allows_fma_contraction());
    for level in [
        OptLevel::Custom(OptTune::for_tier(kir::OptimizationTier::O2, policy)),
        OptLevel::O3 {
            schedule: None,
            fp_policy: policy,
            scoreboard: Default::default(),
        },
    ] {
        evaluate(&module, None, &case, FloatMode::G13, level, None).expect("polynomial exp2");
    }
}
