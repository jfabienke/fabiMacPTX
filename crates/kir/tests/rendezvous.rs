// SPDX-License-Identifier: MIT OR Apache-2.0
//! Two independent two-warp sums. No external PTX corpus or device needed.
use kir::interp::{FloatMode, Launch, ordered_rendezvous, run};
use kir::ir::{Module, Op};

const PAIRS: &str = r#"kir 1
kernel pairs 0 0 0
block ^0
  %0:i32 = special reserved_smem_offset_1
  %1:i32 = special tid.x
  %2:i32 = special laneid
  %3:i32 = const 0x0
  %4:i32 = const 0x1
  %5:i32 = const 0x5
  %6:i32 = alu shr false false rne false false %1 %5
  %7:i32 = alu shl false false rne false false %4 %6
  %8:i32 = alu not false false rne false false %7
  %9:i32 = const 0x3
  %10:i32 = const 0xfffffffe
  %11:i32 = alu and false false rne false false %6 %10
  %12:i32 = alu shl false false rne false false %9 %11
  %13:i32 = const 0xffffffff
  %14:pred = cmp ne false false %2 %3
  cond %14 ^2 | ^1
block ^1
  %15:ptr.shared = address %0
  = atomic and false cta release %15 %8
  br ^2
block ^2
  = barrier sync false false %3
  br ^3
block ^3
  %16:i32 = const 0x20
  %17:i32 = alu add false false rne false false %0 %16
  %18:i32 = alu shl false false rne false false %6 %9
  %19:i32 = alu add false false rne false false %17 %18
  %20:ptr.shared = address %19
  %21:i32 = alu add false false rne false false %6 %4
  = store cta relaxed %20 %21
  = warpbarrier %13
  cond %14 ^5 %3 | ^4
block ^4
  %22:ptr.shared = address %0
  %23:i32 = atomic or false cta acq_rel %22 %7
  br ^5 %23
block ^5 %24:i32
  %25:i32 = const 0x1f
  %26:i32 %27:pred = shuffle idx %24 %3 %25 %13
  %28:i32 = alu or false false rne false false %26 %7
  %29:i32 = alu and false false rne false false %28 %12
  %30:pred = cmp eq false false %29 %12
  cond %30 ^7 | ^6
block ^6
  br ^11
block ^7
  %31:pred = cmp gt false false %2 %4
  cond %31 ^9 | ^8
block ^8
  %32:i32 = alu add false false rne false false %11 %2
  %33:i32 = alu shl false false rne false false %32 %9
  %34:i32 = alu add false false rne false false %17 %33
  %35:ptr.shared = address %34
  %36:i32 = load cta relaxed %35
  %37:i32 = redux add false %36 %9
  = store cta relaxed %35 %37
  br ^9
block ^9
  = warpbarrier %13
  cond %14 ^13 | ^10
block ^10
  %38:ptr.shared = address %0
  %39:i32 = alu not false false rne false false %12
  = atomic and false cta release %38 %39
  br ^13
block ^11
  %40:ptr.shared = address %0
  %41:i32 = load cta acquire %40
  %42:i32 = alu and false false rne false false %41 %7
  %43:i32 = const 0x0
  %44:pred = cmp eq false false %42 %43
  cond %44 ^13 | ^12
block ^12
  br ^11
block ^13
  %45:i32 = const 0x3f
  %46:i32 = alu and false false rne false false %1 %45
  %47:pred = cmp ne false false %46 %3
  cond %47 ^15 | ^14
block ^14
  %48:i32 = load cta relaxed %20
  %49:i32 = alu shl false false rne false false %6 %4
  %50:ptr.global = address %49
  = store gpu relaxed %50 %48
  br ^15
block ^15
  = barrier sync false false %3
  ret
end
"#;

fn launch() -> Launch {
    Launch {
        block: [128, 1, 1],
        ..Launch::default()
    }
}

#[test]
fn rendezvous_preserves_both_tiles_without_polling() {
    let source: Module = PAIRS.parse().expect("KIR");
    let mut baseline = [0; 8];
    let lowered = ordered_rendezvous(
        &source.kernels[0],
        launch(),
        &[],
        &mut baseline,
        &[],
        FloatMode::G13,
    )
    .expect("protocol");
    assert_eq!(baseline, [3, 0, 0, 0, 7, 0, 0, 0]);
    let mut actual = [0; 8];
    run(&lowered, launch(), &[], &mut actual, &[]).expect("barrier kernel");
    assert_eq!(actual, baseline);
    let instructions = lowered.blocks.iter().flat_map(|b| &b.insts);
    assert_eq!(
        instructions
            .clone()
            .filter(|i| matches!(i.op, Op::Barrier { .. }))
            .count(),
        4
    );
    assert!(
        !instructions
            .clone()
            .any(|i| matches!(i.op, Op::Atomic { .. }))
    );
}

#[test]
fn rendezvous_rejects_mismatched_counters_and_partial_writers() {
    for (before, after, reason) in [
        ("release %15 %8", "release %15 %7", "invalid initial clear"),
        (
            "relaxed %20 %21",
            "relaxed %20 %1",
            "nonuniform warp partial",
        ),
        ("acq_rel %22 %7", "acq_rel %22 %4", "arrival is not ordered"),
        ("release %38 %39", "release %38 %12", "invalid release"),
        (
            "load cta acquire",
            "load cta relaxed",
            "unexpected control flow",
        ),
    ] {
        let source: Module = PAIRS.replace(before, after).parse().expect("KIR");
        let err = ordered_rendezvous(
            &source.kernels[0],
            launch(),
            &[],
            &mut [0; 8],
            &[],
            FloatMode::G13,
        )
        .expect_err("invalid protocol");
        assert!(err.to_string().contains(reason), "{err}");
    }
}
