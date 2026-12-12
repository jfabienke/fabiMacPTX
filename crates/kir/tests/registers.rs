use kir::interp::{Launch, run};
use kir::ir::Module;

#[test]
fn dense_and_sparse_registers_agree_across_groups_and_partial_warps() {
    // Swap the two block arguments on a backedge. Each CTA writes its
    // own range and the last warp contains only three active lanes.
    let src = r#"kir 1
kernel swap 0 0 0
block ^0
  %0:i32 = special ctaid.x
  %1:i32 = special ntid.x
  %2:i32 = special tid.x
  %3:i32 = alu mad false false rne false false %0 %1 %2
  %4:i32 = const 0x4
  %5:i32 = alu mul false false rne false false %3 %4
  %6:ptr.global = address %5
  %7:i32 = const 0x0
  %8:i32 = const 0x1
  br ^1 %7 %3 %7
block ^1 %9:i32 %10:i32 %11:i32
  %12:pred = cmp ge false false %11 %8
  cond %12 ^2 | ^1 %10 %9 %8
block ^2
  = store gpu relaxed %6 %9
  ret
end
"#;
    let launch = Launch {
        grid: [3, 1, 1],
        block: [35, 1, 1],
        ..Launch::default()
    };
    let expected: Vec<_> = (0_u32..105).flat_map(u32::to_le_bytes).collect();
    for text in [src.to_owned(), src.replace("%3", "%4000000000")] {
        let module = text.parse::<Module>().expect("valid KIR");
        let mut bytes = vec![0xff; expected.len()];
        run(&module.kernels[0], launch, &[], &mut bytes, &[]).expect("execute");
        assert_eq!(bytes, expected);
    }
}
