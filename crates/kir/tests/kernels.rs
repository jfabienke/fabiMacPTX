use kir::interp::{Launch, pack_params, run};
use kir::ir::{Module, Op};
use kir::ptx::lower;

fn kernel(source: &str, name: &str, launch: Launch, args: &[u64], memory: &mut [u32]) {
    let ir = lower(source).unwrap_or_else(|e| panic!("{e}"));
    let text = ir.to_string();
    let parsed = text
        .parse::<Module>()
        .unwrap_or_else(|e| panic!("{e}\n{text}"));
    assert_eq!(parsed, ir);
    let entry = parsed.kernel(name).expect("named kernel");
    let params = pack_params(entry, args).expect("scalar parameters");
    let mut bytes: Vec<_> = memory.iter().flat_map(|word| word.to_le_bytes()).collect();
    run(entry, launch, &params, &mut bytes, &[]).unwrap_or_else(|e| panic!("{e}\n{text}"));
    for (word, bytes) in memory.iter_mut().zip(bytes.as_chunks::<4>().0) {
        *word = u32::from_le_bytes(*bytes);
    }
}

#[test]
fn saxpy() {
    let ptx = r#"
.entry saxpy(.param .u64 x, .param .u64 y, .param .u32 n, .param .f32 alpha) {
    .reg .b32 %i, %t, %b, %d, %n;
    .reg .b64 %x, %y, %dx, %dy;
    .reg .f32 %alpha, %a, %bval, %v;
    .reg .pred %skip;
    ld.param.u64 %x, [x];
    ld.param.u64 %y, [y];
    ld.param.u32 %n, [n];
    ld.param.f32 %alpha, [alpha];
    cvta.to.global.u64 %x, %x;
    cvta.to.global.u64 %y, %y;
    mov.u32 %t, %tid.x;
    mov.u32 %d, %ntid.x;
    mov.u32 %b, %ctaid.x;
    mad.lo.u32 %i, %b, %d, %t;
    setp.ge.u32 %skip, %i, %n;
    @%skip ret;
    mad.wide.u32 %dx, %i, 4, %x;
    mad.wide.u32 %dy, %i, 4, %y;
    ld.global.f32 %a, [%dx];
    ld.global.f32 %bval, [%dy];
    fma.rn.f32 %v, %a, %alpha, %bval;
    st.global.f32 [%dy], %v;
    ret;
}
"#;
    let x = [-3.0f32, 4.0, 0.25, 2.0, 1.5, 6.0, 7.0];
    let y = [2.0f32, -1.0, 1.5, 8.0, 4.0, 0.0, -2.0];
    let mut memory: Vec<_> = x.iter().chain(&y).map(|v| v.to_bits()).collect();
    let alpha = -1.25f32;
    kernel(
        ptx,
        "saxpy",
        Launch {
            grid: [2, 1, 1],
            block: [4, 1, 1],
            ..Launch::default()
        },
        &[0, 28, 7, u64::from(alpha.to_bits())],
        &mut memory,
    );
    let expected = x
        .iter()
        .zip(y)
        .map(|(&x, y)| alpha.mul_add(x, y).to_bits())
        .collect::<Vec<_>>();
    assert_eq!(memory[7..], expected);
}

#[test]
fn shuffle_reduction() {
    let ptx = r#"
.entry reduce() {
    .reg .b32 %tid, %lane, %value, %other, %off, %addr, %mask;
    .reg .pred %more, %leader;
    mov.u32 %tid, %tid.x;
    mov.u32 %lane, %laneid;
    add.u32 %value, %tid, 1;
    mov.u32 %off, 16;
    activemask.b32 %mask;
AGAIN:
    shfl.sync.down.b32 %other, %value, %off, 31, %mask;
    add.u32 %value, %value, %other;
    shr.u32 %off, %off, 1;
    setp.ne.u32 %more, %off, 0;
    @%more bra AGAIN;
    setp.eq.u32 %leader, %lane, 0;
    shr.u32 %addr, %tid, 5;
    shl.b32 %addr, %addr, 2;
    @%leader st.global.u32 [%addr], %value;
    ret;
}
"#;
    let mut memory = [0; 2];
    kernel(
        ptx,
        "reduce",
        Launch {
            block: [64, 1, 1],
            ..Launch::default()
        },
        &[],
        &mut memory,
    );
    assert_eq!(memory, [(1..=32).sum(), (33..=64).sum()]);
}

#[test]
fn shared_transpose() {
    let ptx = r#"
.entry transpose() {
    .reg .b32 %x, %y, %row, %col, %src, %dst, %off, %v;
    .shared .align 4 .b8 tile[256];
    mov.u32 %x, %tid.x;
    mov.u32 %y, %tid.y;
    mad.lo.u32 %row, %y, 8, %x;
    mad.lo.u32 %col, %x, 8, %y;
    shl.b32 %src, %row, 2;
    shl.b32 %off, %col, 2;
    add.u32 %dst, %src, 256;
    ld.global.u32 %v, [%src];
    st.shared.u32 [%src], %v;
    bar.sync 0;
    ld.shared.u32 %v, [%off];
    st.global.u32 [%dst], %v;
    ret;
}
"#;
    let mut memory = [0; 128];
    for (i, code) in memory[..64].iter_mut().enumerate() {
        *code = i as u32 * 3 + 7;
    }
    kernel(
        ptx,
        "transpose",
        Launch {
            block: [8, 8, 1],
            ..Launch::default()
        },
        &[],
        &mut memory,
    );
    for y in 0..8 {
        for x in 0..8 {
            assert_eq!(memory[64 + y * 8 + x], memory[x * 8 + y]);
        }
    }
}

#[test]
fn shared_atomic_histogram() {
    let ptx = r#"
.entry histogram() {
    .reg .b32 %i, %bucket, %count, %block, %out;
    .reg .pred %first;
    .extern .shared .align 16 .b8 buckets[];
    mov.u32 %i, %tid.x;
    shl.b32 %bucket, %i, 2;
    setp.lt.u32 %first, %i, 4;
    @%first st.shared.u32 [%bucket], 0;
    bar.sync 0;
    and.b32 %bucket, %bucket, 12;
    atom.shared.add.u32 %count, [%bucket], 1;
    bar.sync 0;
    @!%first ret;
    ld.shared.u32 %count, [%bucket];
    mov.u32 %block, %ctaid.x;
    mad.lo.u32 %out, %block, 16, %bucket;
    st.global.u32 [%out], %count;
    ret;
}
"#;
    let mut memory = [0; 8];
    kernel(
        ptx,
        "histogram",
        Launch {
            block: [33, 1, 1],
            grid: [2, 1, 1],
            dynamic_shared: 16,
            ..Launch::default()
        },
        &[],
        &mut memory,
    );
    assert_eq!(memory, [9, 8, 8, 8, 9, 8, 8, 8]);
}

#[test]
fn predicated_loop_and_join() {
    let ptx = r#"
.entry loop_test() {
    .reg .b32 %n, %i, %tid, %addr, %sum, %mask, %bit;
    .reg .pred %skip, %odd;
    mov.u32 %tid, %tid.x;
    rem.u32 %n, %tid, 7;
    mov.u32 %sum, 0;
    mov.u32 %i, 0;
LOOP:
    setp.ge.u32 %skip, %i, %n;
    @%skip bra DONE;
    and.b32 %bit, %i, 1;
    setp.ne.u32 %odd, %bit, 0;
    @%odd add.u32 %sum, %sum, %i;
    add.u32 %i, %i, 1;
    bra LOOP;
DONE:
    activemask.b32 %mask;
    shl.b32 %addr, %tid, 3;
    st.global.u32 [%addr], %sum;
    st.global.u32 [%addr+4], %mask;
    ret;
}
"#;
    let mut memory = [0; 70];
    kernel(
        ptx,
        "loop_test",
        Launch {
            block: [35, 1, 1],
            ..Launch::default()
        },
        &[],
        &mut memory,
    );
    for (lane, pair) in memory.as_chunks::<2>().0.iter().enumerate() {
        assert_eq!(pair[0], (0..lane as u32 % 7).filter(|i| i & 1 == 1).sum());
        assert_eq!(pair[1], if lane < 32 { u32::MAX } else { 7 });
    }
}

#[test]
fn directed_half_arithmetic_and_saturation() {
    let ptx = r#"
.entry half_rounding() {
    .reg .b16 %h, %a, %ulp, %out, %b, %c;
    .reg .b32 %f, %packed;
    mov.b16 %a, 0x3c00;
    mov.b16 %ulp, 0x1000;
    add.rp.f16 %h, %a, %ulp;
    add.rn.f16 %out, %a, %ulp;
    mov.b32 %packed, {%out, %h};
    st.global.b32 [0], %packed;
    mov.b16 %a, 0x0001;
    add.rp.ftz.f16 %h, %a, %a;
    neg.f16 %a, %a;
    add.rm.f16 %out, %a, %a;
    mov.b32 %packed, {%out, %h};
    st.global.b32 [4], %packed;
    mov.b16 %a, 0x3c01;
    mov.b16 %b, 0x3bfe;
    mov.b16 %c, 0xbc00;
    fma.rn.f16 %h, %a, %b, %c;
    add.rp.sat.f16 %out, %a, %b;
    mov.b32 %packed, {%h, %out};
    st.global.b32 [8], %packed;
    cvt.rp.f16.f32 %h, 0f3f801000;
    cvt.rm.f16.f32 %out, 0fbf801000;
    mov.b32 %packed, {%h, %out};
    st.global.b32 [12], %packed;
    mul.rp.f32 %f, 0f3f800001, 0f3f800001;
    st.global.b32 [16], %f;
    cvt.sat.f32.f32 %f, 0f7fc00001;
    st.global.b32 [20], %f;
    ret;
}
"#;
    let mut memory = [0; 6];
    kernel(ptx, "half_rounding", Launch::default(), &[], &mut memory);
    assert_eq!(
        memory,
        [
            0x3c01_3c00,
            0x0000_8002,
            0x3c00_8010,
            0xbc01_3c01,
            0x3f80_0003,
            0
        ]
    );
}

#[test]
fn named_rendezvous_across_divergent_paths() {
    let ptx = r#"
.entry named_bar() {
    .reg .b32 %i, %offset, %peer, %value, %mask;
    .reg .pred %half;
    .shared .align 4 .b8 data[128];
    mov.u32 %i, %tid.x;
    shl.b32 %offset, %i, 2;
    setp.lt.u32 %half, %i, 16;
    @%half bra LEFT;
    st.shared.u32 [%offset], 222;
    barrier.sync 3, 32;
    bra JOIN;
LEFT:
    st.shared.u32 [%offset], 111;
    barrier.sync 3, 32;
JOIN:
    xor.b32 %peer, %offset, 64;
    ld.shared.u32 %value, [%peer];
    activemask.b32 %mask;
    @%half st.global.u32 [%offset], %value;
    @!%half st.global.u32 [%offset], %value;
    st.global.u32 [%offset+128], %mask;
    ret;
}
"#;
    let mut memory = [0; 64];
    kernel(
        ptx,
        "named_bar",
        Launch {
            block: [32, 1, 1],
            ..Launch::default()
        },
        &[],
        &mut memory,
    );
    assert_eq!(memory[..16], [222; 16]);
    assert_eq!(memory[16..32], [111; 16]);
    assert_eq!(memory[32..], [u32::MAX; 32]);
}

#[test]
fn split_warp_barrier_sites_rendezvous() {
    let ptx = r#"
.entry bad() {
    .reg .b32 %tid, %x;
    .reg .pred %odd;
    mov.u32 %tid, %tid.x;
    and.b32 %x, %tid, 1;
    setp.ne.u32 %odd, %x, 0;
    @%odd bra OTHER;
    bar.warp.sync 3;
    ret;
OTHER:
    bar.warp.sync 3;
    ret;
}
"#;
    let module = lower(ptx).expect("valid KIR with split warp barrier sites");
    let entry = module.kernel("bad").expect("bad entry");
    run(
        entry,
        Launch {
            block: [2, 1, 1],
            ..Launch::default()
        },
        &[],
        &mut [],
        &[],
    )
    .expect("lanes with the same mask must rendezvous across barrier sites");
}

#[test]
fn low_precision_packed_conversions() {
    let ptx = r#"
.entry packed() {
    .reg .b32 %tf, %h;
    .reg .b16 %e;
    cvt.rna.tf32.f32 %tf, 0f3f801000;
    st.global.b32 [0], %tf;
    cvt.rn.satfinite.e4m3x2.f32 %e, 512.0, -0.5;
    st.global.b16 [4], %e;
    cvt.rn.f16x2.e4m3x2 %h, %e;
    st.global.b32 [8], %h;
    mov.b16 %e, 0x7f01;
    cvt.rn.f16x2.e4m3x2 %h, %e;
    st.global.b32 [12], %h;
    ret;
}
"#;
    let mut memory = [0; 4];
    kernel(ptx, "packed", Launch::default(), &[], &mut memory);
    assert_eq!(memory, [0x3f80_2000, 0x7eb0, 0x5f00_b800, 0x7e00_1800]);
}

#[test]
fn asynchronous_copy_groups_and_zero_fill() {
    let source = r#"
.entry copy() {
    .reg .b32 %r;
    .reg .pred %ignore;
    .shared .align 16 .b8 shared_mem[16];
    cp.async.ca.shared.global [shared_mem], [0], 4;
    cp.async.commit_group;
    cp.async.ca.shared.global [shared_mem+4], [4], 4, 2;
    cp.async.commit_group;
    cp.async.wait_group 1;
    ld.shared.u32 %r, [shared_mem];
    st.global.u32 [8], %r;
    setp.eq.u32 %ignore, 0, 0;
    cp.async.ca.shared.global [shared_mem+8], [1024], 4, %ignore;
    cp.async.wait_all;
    bar.sync 0;
    ld.shared.u32 %r, [shared_mem+4];
    st.global.u32 [12], %r;
    ld.shared.u32 %r, [shared_mem+8];
    st.global.u32 [16], %r;
    ret;
}
"#;
    let mut memory = [0x0102_0304, 0x1122_3344, u32::MAX, u32::MAX, u32::MAX];
    kernel(source, "copy", Launch::default(), &[], &mut memory);
    assert_eq!(memory[2..], [0x0102_0304, 0x3344, 0]);
}

#[test]
fn module_static_data_is_shared_between_launches() {
    let ptx = r#"
.global .align 4 .u32 g;
.const .align 4 .u32 c[2] = {23, 55};
.entry update() {
    .reg .b32 %v;
    ld.const.u32 %v, [c+4];
    st.global.u32 [g], %v;
    ret;
}
.entry read() {
    .reg .b32 %v, %w;
    ld.global.u32 %v, [g];
    ld.const.u32 %w, [c];
    add.u32 %v, %v, %w;
    st.global.u32 [g], %v;
    ret;
}
"#;
    let original = lower(ptx).expect("static global and const lowering");
    let parsed = original
        .to_string()
        .parse::<Module>()
        .expect("parse static data");
    assert_eq!(original, parsed);
    let mut memory = kir::interp::static_memory(&parsed).expect("initialize both state spaces");
    for name in ["update", "read"] {
        run(
            parsed.kernel(name).expect("named entry"),
            Launch::default(),
            &[],
            &mut memory.global,
            &memory.constant,
        )
        .expect("run entry against shared global allocation");
    }
    assert_eq!(memory.global, 78u32.to_le_bytes());
}

#[test]
fn verifier_rejects_non_dominating_use() {
    let text = "
kir 1
kernel broken 0 0 0
block ^0
    %0:pred = const 1
    cond %0 ^1 | ^2
block ^1
    %1:i32 = const 3
    br ^2
block ^2
    %2:i32 = alu add false false rne false false %1 %1
    ret
end
";
    let err = text
        .parse::<Module>()
        .expect_err("definition comes from only one branch");
    assert!(err.to_string().contains("does not dominate"), "{err}");
}

#[test]
fn verifier_rejects_wrong_block_argument_type() {
    let text = "
kir 1
kernel broken 0 0 0
block ^0
    %0:i32 = const 1
    br ^1 %0
block ^1 %1:pred
    ret
end
";
    let err = text
        .parse::<Module>()
        .expect_err("block argument type mismatch");
    assert!(err.to_string().contains("argument type mismatch"), "{err}");
}

#[test]
fn mma_lowers_to_typed_fragments() {
    let ptx = r#"
.entry matrix() {
    .reg .b32 %a<4>, %b<2>;
    .reg .f32 %c<4>, %d<4>;
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32
        {%d0, %d1, %d2, %d3}, {%a0, %a1, %a2, %a3}, {%b0, %b1}, {%c0, %c1, %c2, %c3};
    ret;
}
"#;
    let module = lower(ptx).expect("lower a typed matrix operation");
    let text = module.to_string();
    assert!(text.contains("frag4.f32"));
    assert!(text.contains("matrix mma.m16n8k16 f16"));
    assert!(
        lower(ptx.replace("m16n8k16", "m16n8k32").as_str())
            .expect("preserve unknown fragments")
            .to_string()
            .contains("opaque mma.sync")
    );
    assert!(lower(ptx.replace("{%b0, %b1}", "{%b0}").as_str()).is_err());
    assert_eq!(
        text.parse::<Module>().expect("round-trip matrix operation"),
        module
    );
    let entry = module.kernel("matrix").expect("matrix entry");
    // The recorded launch has one lane and leaves all input fragments undefined.
    let err =
        run(entry, Launch::default(), &[], &mut [], &[]).expect_err("MMA needs all warp lanes");
    assert!(
        err.to_string().contains("requires a complete warp"),
        "{err}"
    );
}

#[test]
fn parameter_storage_bit_fields_and_timers() {
    let source = r#"
.entry words(.param .u32 input) {
    .reg .b64 %ptr, %a, %b, %delta;
    .reg .b32 %w, %answer;
    .param .align 8 .b8 slot[8];
    mov.u64 %ptr, input;
    ld.param.u32 %w, [%ptr];
    st.param.b32 [slot+4], %w;
    ld.param.b32 %w, [slot+4];
    bfi.b32 %answer, %w, 0xab00, 0x104, 0x108;
    st.global.b32 [0], %answer;
    bfi.b64 %a, 3, 0, 63, 2;
    st.global.b64 [8], %a;
    bfind.shiftamt.u64 %answer, %a;
    st.global.b32 [16], %answer;
    bfind.s64 %answer, -9;
    st.global.b32 [20], %answer;
    bfind.s32 %answer, -1;
    st.global.b32 [24], %answer;
    bmsk.clamp.b32 %answer, 30, 32;
    st.global.b32 [28], %answer;
    bmsk.wrap.b32 %answer, 62, 33;
    st.global.b32 [32], %answer;
    shf.r.clamp.b32 %answer, 1, 0x1234, 33;
    st.global.b32 [36], %answer;
    shf.l.wrap.b32 %answer, 0x80000000, 0x1234, 33;
    st.global.b32 [40], %answer;
    mov.u32 %answer, %envreg2;
    st.global.b32 [44], %answer;
    mov.u64 %a, %globaltimer;
    nanosleep.u32 100;
    mov.u64 %b, %clock64;
    sub.u64 %delta, %b, %a;
    st.global.b64 [48], %delta;
    ret;
}
"#;
    let mut memory = [0; 14];
    kernel(source, "words", Launch::default(), &[0x35], &mut memory);
    assert_eq!(
        memory[..12],
        [
            0xa350,
            0,
            0,
            0x8000_0000,
            0,
            3,
            u32::MAX,
            0xc000_0000,
            0x4000_0000,
            0x1234,
            0x2469,
            0
        ]
    );
    assert!(memory[12] > 0);
    assert_eq!(memory[13], 0);
    let invalid = source.replace("[slot+4]", "[slot+6]");
    let why = lower(invalid.as_str()).expect_err("direct parameter access must fit its object");
    assert!(why.to_string().contains("outside object"), "{why}");
    let invalid = source.replace("[slot+4]", "[input]");
    let why = lower(invalid.as_str()).expect_err("entry arguments are read-only");
    assert_eq!(why.opcode.as_deref(), Some("st.param.b32"));
}

#[test]
fn mixed_arrive_sync_and_legacy_vote() {
    let source = r#"
.entry handoff() {
    .shared .align 4 .b8 shared_mem[4];
    .reg .b32 %tid, %addr, %value, %ballot;
    .reg .pred %consumer, %producer0, %odd;
    mov.u32 %tid, %tid.x;
    setp.ge.u32 %consumer, %tid, 32;
    @%consumer bra CONSUMER;
    setp.eq.u32 %producer0, %tid, 0;
    @%producer0 st.shared.u32 [shared_mem], 19;
    barrier.cta.arrive 1, 64;
    ret;
CONSUMER:
    barrier.cta.sync 1, 64;
    ld.shared.u32 %value, [shared_mem];
    and.b32 %ballot, %tid, 1;
    setp.ne.u32 %odd, %ballot, 0;
    vote.ballot.b32 %ballot, %odd;
    xor.b32 %value, %value, %ballot;
    shl.b32 %addr, %tid, 2;
    st.global.u32 [%addr], %value;
    ret;
}
"#;
    let mut memory = [0; 64];
    kernel(
        source,
        "handoff",
        Launch {
            block: [64, 1, 1],
            ..Launch::default()
        },
        &[],
        &mut memory,
    );
    assert_eq!(memory[0..32], [0; 32]);
    assert_eq!(memory[32..], [0xaaaa_aaaa ^ 19; 32]);
}

#[test]
fn register_matrix_transpose() {
    let source = r#"
.entry transpose() {
    .reg .b32 %lane, %off, %in, %out;
    mov.u32 %lane, %laneid;
    shl.b32 %off, %lane, 2;
    ld.global.b32 %in, [%off];
    movmatrix.sync.aligned.m8n8.trans.b16 %out, %in;
    st.global.b32 [%off+128], %out;
    ret;
}
"#;
    let mut memory = [0; 64];
    for (lane, packed) in memory[..32].iter_mut().enumerate() {
        let start = 2 * lane as u32;
        *packed = start | ((start + 1) << 16);
    }
    kernel(
        source,
        "transpose",
        Launch {
            block: [32, 1, 1],
            ..Launch::default()
        },
        &[],
        &mut memory,
    );
    let transposed: Vec<_> = (0..8)
        .flat_map(|column| (0..8).map(move |row| 8 * row + column))
        .collect();
    for (word, pair) in memory[32..].iter().zip(transposed.as_chunks::<2>().0) {
        assert_eq!(*word, pair[0] | (pair[1] << 16));
    }
}

#[test]
fn comparison_variants_and_e5m2() {
    let source = r#"
.entry numeric() {
    .reg .b32 %f;
    .reg .b16 %e;
    set.eq.f32.f32 %f, 3.0, 3.0;
    st.global.b32 [0], %f;
    set.lt.u32.f32 %f, -3.0, 3.0;
    st.global.b32 [4], %f;
    min.NaN.f32 %f, 1.0, 0f7fc01234;
    st.global.b32 [8], %f;
    max.f32 %f, 0f80000000, 0f00000000;
    st.global.b32 [12], %f;
    cvt.rn.satfinite.e5m2x2.f32 %e, 0f7f800000, -0.5;
    st.global.b16 [16], %e;
    cvt.rn.f16x2.e5m2x2 %f, %e;
    st.global.b32 [20], %f;
    cvt.pack.sat.s8.s32.b32 %f, -300, 555, 0xabcd;
    st.global.b32 [24], %f;
    cvt.pack.sat.u4.s32.b32 %f, -2, 20, 0xabcdef;
    st.global.b32 [28], %f;
    ret;
}
"#;
    let mut memory = [0; 8];
    kernel(source, "numeric", Launch::default(), &[], &mut memory);
    assert_eq!(
        memory,
        [
            0x3f80_0000,
            u32::MAX,
            0x7fc0_0000,
            0,
            0x7bb8,
            0x7b00_b800,
            0xabcd_807f,
            0xabcd_ef0f
        ]
    );
}

#[test]
fn opaque_texture_preserves_handles_coordinates_and_lod() {
    let source = r#"
.version 8.7
.target sm_89
.address_size 64
.entry lookup(.param .b64 tex_handle) {
    .reg .b64 %h;
    .reg .f32 %r<4>;
    ld.param.b64 %h, [tex_handle];
    tex.level.1d.v4.f32.f32 {%r0,%r1,%r2,%r3}, [%h,{1.0}], 3.0;
    st.global.f32 [0], %r3;
    ret;
}
"#;
    let module = lower(source).expect("lower texture to an opaque opcode");
    let text = module.to_string();
    let parsed = text.parse::<Module>().expect("round-trip opaque texture");
    assert_eq!(module, parsed);
    let entry = parsed.kernel("lookup").expect("texture kernel");
    let op = entry
        .blocks
        .iter()
        .flat_map(|block| &block.insts)
        .find(|inst| matches!(inst.op, Op::OpaqueTexture(_)))
        .expect("preserved texture lookup");
    assert_eq!(op.args.len(), 3);
    let mut memory = [0; 4];
    let error = run(entry, Launch::default(), &[0; 8], &mut memory, &[])
        .expect_err("the recorded handle has no bound texture or sampler");
    assert!(
        error.to_string().contains(
            "texture lookup requires bound texture and sampler resources: tex.level.1d.v4.f32.f32"
        ),
        "{error}"
    );
    assert_eq!(memory, [0; 4]);
}
