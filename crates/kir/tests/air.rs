// SPDX-License-Identifier: MIT OR Apache-2.0
use kir::air::{is_air_source, lower};
use kir::ir::{Module, Op, Type};

const OPAQUE: &str = include_str!("../../../examples/air/pointwise.ll");
const TYPED: &str = include_str!("../../../benchmarks/cuda/workloads/scaling.ll");

#[test]
fn metadata_selects_entries_and_orders_the_abi_by_buffer_slot() {
    let source = OPAQUE
        .replace("!air.kernel = !{!9, !16}", "!air.kernel = !{!16}")
        .replace(
            "!17 = !{!12, !18, !19, !20, !21}",
            "!17 = !{!21, !19, !18, !20, !12}",
        )
        .replace("location_index\", i32 1,", "location_index\", i32 99,")
        .replace("location_index\", i32 2,", "location_index\", i32 1,")
        .replace("location_index\", i32 99,", "location_index\", i32 2,");
    let m = lower(&source).expect("shuffled buffer slots");
    assert_eq!(m.kernels.len(), 1);
    let k = m.kernel("saxpy").expect("selected entry");
    let abi: Vec<_> = k
        .params
        .iter()
        .map(|p| (p.name.as_str(), p.offset, p.ty))
        .collect();
    assert_eq!(
        abi,
        [
            ("x", 0, Type::I64),
            ("a", 8, kir::ir::Scalar::F32.into()),
            ("y", 16, Type::I64),
            ("n", 24, Type::I32),
        ]
    );
    assert_eq!(k.layout.param, 28);
}

#[test]
fn both_xcode_and_llvm_dis_inputs_round_trip_through_verified_kir() {
    for source in [TYPED, OPAQUE] {
        assert!(is_air_source(source));
        let m = lower(source).expect("AIR");
        assert_eq!(m.to_string().parse::<Module>().expect("KIR"), m);
    }
    let m = lower(TYPED).expect("scaling kernels");
    assert_eq!(m.kernels.len(), 6);
    let row = m.kernel("row_sum").expect("reduction");
    assert_eq!(row.layout.shared, 32);
    assert!(row.blocks.iter().any(|b| b.args.len() == 2));
    assert!(
        row.blocks
            .iter()
            .flat_map(|b| &b.insts)
            .any(|i| matches!(i.op, Op::Barrier { .. }))
    );
    assert!(!is_air_source(
        "// !air.kernel = !{}\n.version 7.0\n.entry example() { ret; }"
    ));
}

#[test]
fn unsupported_operations_and_inconsistent_metadata_fail_the_entire_module() {
    for (from, to) in [
        ("air64_v28-apple", "x86_64-apple"),
        ("!air.kernel =", "!air.vertex ="),
        ("!air.kernel = !{!9, !16}", "!air.kernel = !{!9, !9}"),
        ("!11 = !{!12, !13, !14, !15}", "!11 = !{!12, !13, !14}"),
        ("location_index\", i32 1,", "location_index\", i32 0,"),
        ("location_index\", i32 1,", "location_index\", i32 4,"),
        ("air.arg_type_size\", i32 4", "air.arg_type_size\", i32 8"),
        ("air.buffer_size\", i32 4", "air.buffer_size\", i32 16"),
        ("air.thread_position_in_grid", "air.unknown"),
        ("air.read_write", "air.read"),
        ("ptr addrspace(2) %3", "ptr addrspace(1) %3"),
        ("load float,", "load volatile float,"),
        ("@air.fma.f32", "@other.fma.f32"),
        ("icmp ugt", "icmp unsupported"),
        ("br label %16", "br label %99"),
    ] {
        let changed = OPAQUE.replacen(from, to, 1);
        assert_ne!(changed, OPAQUE);
        assert!(
            lower(&changed).is_err(),
            "unexpected success for {from} -> {to}"
        );
    }
}

#[test]
fn invalid_loop_inputs_barrier_flags_and_shared_geps_are_rejected() {
    for (from, to) in [
        ("[ %19, %15 ]", "[ %19, %13 ]"),
        ("[ %19, %15 ]", "[ %19, %7 ]"),
        (
            "@air.wg.barrier(i32 2, i32 1)",
            "@air.wg.barrier(i32 1, i32 1)",
        ),
        ("i64 0, i64 %44", "i64 1, i64 %44"),
        (
            "getelementptr inbounds [8 x float]",
            "getelementptr inbounds [4 x float]",
        ),
        (
            "float addrspace(1)* %9, align",
            "i32 addrspace(1)* %9, align",
        ),
    ] {
        let changed = TYPED.replacen(from, to, 1);
        assert_ne!(changed, TYPED);
        assert!(
            lower(&changed).is_err(),
            "unexpected success for {from} -> {to}"
        );
    }
}
