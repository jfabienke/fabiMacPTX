// SPDX-License-Identifier: MIT OR Apache-2.0
use kir::interp::{FloatMode, Launch, collective_split, run};
use kir::ir::{Kernel, Op};

const TILE: &str = r#"
.entry tile() {
    .shared .align 8 .b8 state[8];
    .reg .b64 %token;
    .reg .b32 %n, %x;
    .reg .pred %p;
    mov.u32 %x, %tid.x;
    setp.ne.u32 %p, %x, 0;
    @%p bra READY;
    mov.u32 %n, 256;
    mbarrier.init.shared.b64 [state], %n;
READY:
    bar.sync 0;
    mbarrier.arrive.shared.b64 %token, [state];
POLL:
    mbarrier.test_wait.shared.b64 %p, [state], %token;
    @!%p bra POLL;
    mbarrier.arrive.shared.b64 %token, [state];
WAIT:
    mbarrier.test_wait.shared.b64 %p, [state], %token;
    @!%p bra WAIT;
    ret;
}"#;

fn specialize(src: &str, block: [u32; 3]) -> Result<Kernel, kir::Error> {
    let module = kir::ptx::lower(src).expect("split tile");
    let launch = Launch {
        block,
        ..Default::default()
    };
    collective_split(
        &module.kernels[0],
        launch,
        &[],
        &mut [],
        &[],
        FloatMode::G13,
    )
}

#[test]
fn both_full_rounds_become_collectives() {
    let block = [16, 16, 1];
    let lowered = specialize(TILE, block).expect("complete split barrier");
    let ops = || lowered.blocks.iter().flat_map(|b| &b.insts).map(|i| &i.op);
    assert_eq!(ops().filter(|o| matches!(o, Op::Barrier { .. })).count(), 3);
    assert!(!ops().any(|o| matches!(o, Op::Atomic { .. } | Op::Store(_) | Op::Load(_))));
    run(
        &lowered,
        Launch {
            block,
            ..Default::default()
        },
        &[],
        &mut [],
        &[],
    )
    .expect("all lanes exit");
}

#[test]
fn refuses_partial_counts_repeated_phases_and_aliases() {
    assert!(specialize(TILE, [16, 8, 1]).is_err());
    for src in [
        TILE.replace("bar.sync 0;", ""),
        TILE.replace("256;", "128;"),
        TILE.replace(
            "WAIT:\n",
            "mbarrier.arrive.shared.b64 %token, [state];\nWAIT:\n",
        ),
        TILE.replace("bar.sync 0;", "bar.sync 0; ld.shared.u32 %n, [state];"),
    ] {
        assert!(specialize(&src, [16, 16, 1]).is_err());
    }
}

fn warp_program() -> String {
    let mut source = String::from(
        r#"
.entry warp() {
    .shared .align 8 .b8 state[8];
    .reg .b64 %token, %addr;
    .reg .b32 %n, %lane, %old, %new;
    .reg .pred %p, %skip;
    mov.u64 %addr, 4;
    mov.u32 %lane, %tid.x;
    setp.ne.u32 %skip, %lane, 0;
    @%skip bra INIT;
    mov.u32 %n, 32;
    mbarrier.init.shared.b64 [state], %n;
INIT:
    barrier.sync 0;
"#,
    );
    for round in 0..2 {
        source.push_str(&format!(
            r#"
    mbarrier.arrive.shared.b64 %token, [state];
    mbarrier.test_wait.shared.b64 %p, [state], %token;
    @%p bra DONE{round};
    mbarrier.test_wait.shared.b64 %p, [state], %token;
DONE{round}:
    barrier.sync 0;
    @%skip bra NEXT{round};
    atom.add.release.gpu.u32 %old, [%addr], 2147483648;
    ld.acquire.gpu.u32 %new, [%addr];
NEXT{round}:
    barrier.sync 0;
"#
        ));
    }
    source.push_str("    ret;\n}");
    source
}

#[test]
fn one_warp_requires_two_grid_phase_changes_and_no_slow_poll() {
    let launch = Launch {
        block: [32, 1, 1],
        dynamic_shared: 256,
        ..Default::default()
    };
    let specialize = |src: &str| {
        let module = kir::ptx::lower(src).expect("split reduction");
        let mut global = [0; 8];
        let lowered = collective_split(
            &module.kernels[0],
            launch,
            &[],
            &mut global,
            &[],
            FloatMode::G13,
        )?;
        assert_eq!(global, [0; 8]);
        Ok::<_, kir::Error>(lowered)
    };
    let source = warp_program();
    let kernel = specialize(&source).expect("both arrivals completed");
    let barriers = kernel
        .blocks
        .iter()
        .flat_map(|b| &b.insts)
        .filter(|i| matches!(i.op, Op::Barrier { .. }));
    assert_eq!(barriers.count(), 7);
    let mut global = [0; 8];
    run(&kernel, launch, &[], &mut global, &[]).expect("specialized warp");
    assert_eq!(global, [0; 8]);
    for invalid in [
        source.replace("2147483648;", "1;"),
        source.replace("ld.acquire.gpu.u32 %new, [%addr];", ""),
        source.replace("@%p bra DONE", "@!%p bra DONE"),
        source.replace("NEXT0:\n    barrier.sync 0;", "NEXT0:"),
    ] {
        assert!(specialize(&invalid).is_err());
    }
}
