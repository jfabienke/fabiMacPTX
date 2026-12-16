use kir::Error;
use kir::interp::{Launch, run};
use kir::ptx::lower;

fn run_pair(source: &str, global: &mut [u8]) -> Result<(), Error> {
    let module = lower(source).expect("valid KIR");
    let entry = module.kernel("pair").expect("pair entry");
    run(
        entry,
        Launch {
            block: [2, 1, 1],
            ..Launch::default()
        },
        &[],
        global,
        &[],
    )
}

#[test]
fn masked_predicates_ignore_only_irrelevant_undefined_bits() {
    let source = r#"
.entry pair() {
    .reg .b32 %tid, %flag;
    .reg .pred %known, %missing, %p;
    mov.u32 %tid, %tid.x;
    setp.eq.u32 %known, %tid, %tid;
    or.pred %p, %missing, %known;
    selp.u32 %flag, 1, 0, %p;
    mul.lo.u32 %tid, %tid, 4;
    st.global.u32 [%tid], %flag;
    ret;
}
"#;
    let mut memory = [0xff; 8];
    run_pair(source, &mut memory).expect("true OR undefined");
    assert_eq!(memory, [1, 0, 0, 0, 1, 0, 0, 0]);
    let and = source.replace(
        "or.pred %p, %missing, %known",
        "and.pred %p, %known, %missing",
    );
    run_pair(&and.replace("setp.eq", "setp.ne"), &mut memory).expect("false AND undefined");
    assert_eq!(memory, [0; 8]);
    for program in [
        source.replace("setp.eq", "setp.ne"),
        and,
        source.replace("or.pred", "xor.pred"),
    ] {
        let err = run_pair(&program, &mut memory).expect_err("undefined bit affects the output");
        assert!(
            err.to_string().contains("undefined memory operand"),
            "{err}"
        );
    }
}

#[test]
fn shuffle_transports_undefined_padding_without_losing_its_bounds_predicate() {
    let ptx = r#"
.entry pair() {
    .reg .b32 %pad, %out, %flag, %tid;
    .reg .pred %valid;
    mov.u32 %tid, %tid.x;
    shfl.sync.down.b32 %out|%valid, %pad, 1, 1, 3;
    selp.u32 %flag, 1, 0, %valid;
    mul.lo.u32 %tid, %tid, 4;
    st.global.u32 [%tid], %flag;
    ret;
}
"#;
    let mut memory = [0xff; 8];
    run_pair(ptx, &mut memory).expect("only the predicate is observed");
    assert_eq!(memory, [1, 0, 0, 0, 0, 0, 0, 0]);

    let store = ptx.replace("[%tid], %flag", "[%tid], %out");
    let err = run_pair(&store, &mut memory).expect_err("cannot store undefined payload");
    assert!(
        err.to_string().contains("undefined memory operand"),
        "{err}"
    );

    let control = ptx.replace("%pad, 1, 1, 3", "%tid, %pad, 1, 3");
    let err = run_pair(&control, &mut memory).expect_err("undefined shuffle offset");
    assert!(err.to_string().contains("defined scalar"), "{err}");
}

#[test]
fn split_warp_barrier_orders_shared_memory() {
    let ptx = r#"
.entry pair() {
    .reg .b32 %tid, %value;
    .reg .pred %reader;
    .shared .align 4 .b8 data[4];
    mov.u32 %tid, %tid.x;
    setp.eq.u32 %reader, %tid, 0;
    @%reader bra READ;
    add.u32 %value, %tid, 4;
    mul.lo.u32 %value, %value, 3;
    add.u32 %value, %value, 4;
    st.shared.u32 [data], %value;
    bar.warp.sync 3;
    ret;
READ:
    bar.warp.sync 3;
    ld.shared.u32 %value, [data];
    st.global.u32 [0], %value;
    ret;
}
"#;
    let mut memory = [0; 4];
    run_pair(ptx, &mut memory).expect("matching barriers release the reader and writer");
    assert_eq!(u32::from_le_bytes(memory), 19);
}

#[test]
fn incompatible_warp_operations_deadlock() {
    let ptx = r#"
.entry pair() {
    .reg .b32 %tid, %ballot;
    .reg .pred %voter;
    mov.u32 %tid, %tid.x;
    setp.eq.u32 %voter, %tid, 1;
    @%voter bra VOTE;
    bar.warp.sync 3;
    ret;
VOTE:
    vote.sync.ballot.b32 %ballot, %voter, 3;
    ret;
}
"#;
    let err = run_pair(ptx, &mut []).expect_err("a vote cannot complete a barrier");
    assert!(err.to_string().contains("deadlock"), "{err}");

    let ptx = ptx.replace(
        "vote.sync.ballot.b32 %ballot, %voter, 3;",
        "bar.warp.sync 7;",
    );
    let err = run_pair(&ptx, &mut []).expect_err("different masks cannot complete a barrier");
    assert!(err.to_string().contains("deadlock"), "{err}");
}
