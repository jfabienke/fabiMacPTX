// SPDX-License-Identifier: MIT OR Apache-2.0
use kir::ir::Module;
use kir_eval::{CaseSpec, FloatMode, Launch, evaluate_wave64, load_case, parse_module_auto};

const WARPS: &str = include_str!("../../../examples/kir/logical_warps.kir");

fn kernel(body: &str) -> Module {
    format!(
        "kir 1
kernel probe 0 0 8
param out i64 0 8
block ^0
  %0:i64 = const 0x0
  %1:ptr.param = address %0
  %2:i64 = load gpu relaxed %1
  %3:i32 = special tid.x
  %4:i32 = special laneid
  %5:i32 = const 0xffffffff
  %6:i32 = const 0x1f
  %7:i32 = const 0x1
  %8:i32 = const 0x0
{body}
  %16:i64 = cvt false false false rne false false %3
  %17:i64 = const 0x4
  %18:i64 = alu mul false false rne false false %16 %17
  %19:i64 = alu add false false rne false false %2 %18
  %20:ptr.global = address %19
  = store gpu relaxed %20 %15
  ret
end"
    )
    .parse()
    .expect("probe kernel")
}

fn guarded(words: &[u32]) -> CaseSpec {
    let n = words.len();
    load_case(&format!(
        r#"{{
        "block":[{n},1,1],"buffer_guards":true,
        "bufs":{{"out":{{"u32_fill":[4294967295,{n}]}}}},
        "params":[{{"buf":"out"}}],"check":{{"buf":"out","u32":{words:?}}}
    }}"#
    ))
    .expect("guarded case")
}

#[test]
fn ballots_broadcasts_and_lanes_stay_local_across_workgroup_shapes_and_tails() {
    let module: Module = WARPS.parse().expect("two warps");
    for n in [
        1_u32, 31, 32, 33, 35, 36, 63, 64, 65, 95, 96, 127, 128, 129, 1024,
    ] {
        let expected = (0..n)
            .map(|id| {
                let ballot = if n > 35 && id / 32 == 1 { 8 } else { 0 };
                (ballot << 8) | ((id & !31) << 1) | (id & 31)
            })
            .collect::<Vec<_>>();
        let case = guarded(&expected);
        let result =
            evaluate_wave64(&module, None, &case, FloatMode::Ptx, true).expect("three ways");
        let s = result.stats;
        assert!(result.g13_checked);
        assert_eq!(s.waves, u64::from(n.div_ceil(64)));
        assert_eq!(s.partial_waves, u64::from(n % 64 != 0));
        assert_eq!((s.shuffles, s.votes), (s.waves, s.waves));
        if n == 64 {
            for block in [[16, 4, 1], [8, 8, 1]] {
                let other = case.with_launch(Launch {
                    block,
                    ..case.launch()
                });
                let observed =
                    evaluate_wave64(&module, None, &other, FloatMode::G13, true).expect("2D");
                assert_eq!(observed.output, result.output);
            }
        }
    }
}

#[test]
fn dynamic_masks_can_form_disjoint_sets_in_each_half_and_select_bit_63() {
    let m = kernel(
        "  %9:i32 = alu and false false rne false false %3 %7
  %10:pred = cmp eq false false %9 %8
  %11:i32 = const 0x55555555
  %12:i32 = const 0xaaaaaaaa
  %13:i32 = select %10 %11 %12
  %14:pred = cmp eq false false %4 %6
  %15:i32 = vote ballot %14 %13",
    );
    let expected: Vec<_> = (0..97)
        .map(|id| if id < 96 && id % 2 == 1 { 1 << 31 } else { 0 })
        .collect();
    let result =
        evaluate_wave64(&m, None, &guarded(&expected), FloatMode::Ptx, false).expect("masked vote");
    assert_eq!(result.stats.votes, 2);
}

#[test]
fn segmented_shuffles_preserve_bounds_and_missing_sources() {
    for mode in ["up", "down", "down_zero", "idx", "bfly"] {
        // Four 8-lane segments in each logical half. The final segment has 3 lanes.
        let ctrl = if mode == "up" { "0x1800" } else { "0x1807" };
        let m = kernel(&format!(
            "  %9:i32 = const {ctrl}
  %10:i32 = const 0x3
  %11:i32 %12:pred = shuffle {mode} %3 %10 %9 %5
  %13:i32 = const 0x100
  %14:i32 = select %12 %13 %8
  %15:i32 = alu or false false rne false false %11 %14"
        ));
        let expected: Vec<_> = (0_u32..99)
            .map(|id| {
                let target = match mode {
                    "up" => id.wrapping_sub(3),
                    "idx" => (id & !7) | 3,
                    "bfly" => id ^ 3,
                    _ => id + 3,
                };
                let valid = id / 8 == target / 8;
                let source = if !valid {
                    id
                } else if target < 99 {
                    target
                } else if mode == "down_zero" {
                    0
                } else {
                    id
                };
                source | if valid { 256 } else { 0 }
            })
            .collect();
        evaluate_wave64(&m, None, &guarded(&expected), FloatMode::Ptx, false).expect(mode);
    }
}

#[test]
fn divergent_active_masks_rejoin_before_the_next_collective() {
    let m = kernel(
        "  %9:i32 = alu and false false rne false false %3 %7
  %10:pred = cmp eq false false %9 %8
  cond %10 ^1 | ^2
block ^1
  %11:i32 = activemask
  = warpbarrier %11
  br ^3 %11
block ^2
  %12:i32 = activemask
  = warpbarrier %12
  br ^3 %12
block ^3 %13:i32
  %14:i32 = vote ballot %10 %5
  %15:i32 = alu xor false false rne false false %13 %14",
    );
    let expected: Vec<_> = (0..67)
        .map(|id| match (id % 2, id < 64) {
            (0, _) => 0,
            (_, true) => u32::MAX,
            _ => 7,
        })
        .collect();
    let result =
        evaluate_wave64(&m, None, &guarded(&expected), FloatMode::Ptx, false).expect("reconverged");
    assert_eq!(result.stats.divergent_branches, 2);
    assert_eq!(result.stats.warp_barriers, 4);
    assert_eq!(result.stats.votes, 2);
}

#[test]
fn lanes_reconverge_after_different_loop_trip_counts() {
    let m = kernel(
        "  br ^1 %8
block ^1 %9:i32
  %10:i32 = alu add false false rne false false %9 %7
  %11:pred = cmp lt false false %10 %4
  cond %11 ^1 %10 | ^2 %10
block ^2 %12:i32
  %15:i32 = redux add false %12 %5",
    );
    // Trip counts per warp are 1, 1, 2, ..., 31. The last wave has one lane.
    let mut expected = [497; 65];
    expected[64] = 1;
    let result =
        evaluate_wave64(&m, None, &guarded(&expected), FloatMode::Ptx, false).expect("loop exit");
    assert_eq!(result.stats.divergent_branches, 30);
    assert_eq!(result.stats.reductions, 2);
}

#[test]
fn unaligned_sync_still_requires_a_single_workgroup_site() {
    let case = guarded(&(0..128).collect::<Vec<_>>());
    let m = kernel(
        "  = barrier sync false false %8
  %15:i32 = special tid.x",
    );
    let result = evaluate_wave64(&m, None, &case, FloatMode::Ptx, false).expect("same site");
    assert_eq!(result.stats.workgroup_barriers, 1);
    let split = kernel(
        "  %9:i32 = const 0x40
  %10:pred = cmp lt false false %3 %9
  cond %10 ^1 | ^2
block ^1
  = barrier sync false false %8
  br ^3
block ^2
  = barrier sync false false %8
  br ^3
block ^3
  %15:i32 = special tid.x",
    );
    let err = evaluate_wave64(&split, None, &case, FloatMode::Ptx, false)
        .expect_err("different sites in the same CTA");
    assert_eq!(err.stage, "wave64");
    assert!(err.message.contains("different workgroup barrier sites"));
}

#[test]
fn reduction_and_warp_indexing_restart_in_each_half() {
    let m = kernel(
        "  %9:i32 = special warpid
  %10:i32 = special warpsize
  %11:i32 = alu mul false false rne false false %9 %10
  %12:i32 = alu add false false rne false false %11 %4
  %15:i32 = redux add false %12 %5",
    );
    let expected: Vec<_> = (0_u32..97)
        .map(|id| {
            let base = id & !31;
            (base..(base + 32).min(97)).sum()
        })
        .collect();
    let r = evaluate_wave64(&m, None, &guarded(&expected), FloatMode::Ptx, false)
        .expect("partitioned sum");
    assert_eq!(r.stats.reductions, 2);
}

#[test]
fn row_reduction_and_guard_bytes_agree_across_all_frontends() {
    let case =
        load_case(include_str!("../../../examples/kir/row_sum.case.json")).expect("two rows");
    for src in [
        include_str!("../../../benchmarks/cuda/workloads/scaling.kir"),
        include_str!("../../../benchmarks/cuda/workloads/scaling.ptx"),
        include_str!("../../../benchmarks/cuda/workloads/scaling.ll"),
    ] {
        let (module, fmt) = parse_module_auto(src).expect("scaling kernels");
        let result =
            evaluate_wave64(&module, Some("row_sum"), &case, FloatMode::G13, true).expect(fmt);
        let s = result.stats;
        assert_eq!(
            (s.waves, s.shuffles, s.workgroup_barriers),
            (8, 46, 2),
            "{fmt}"
        );
        assert_eq!(result.output.len(), case.initial_memory().len());
    }
}

#[test]
fn packed_bytes_and_tagged_local_addresses_are_private_across_waves() {
    let mut m = kernel(
        "  %9:i8 = cvt false false false rne false false %3
  %10:i8 = const 0xfe
  %11:v4.i8 = pack %9 %10 %9 %10
  %12:ptr.local = address %8
  %13:ptr.generic = spacecast %12
  = store cta relaxed %13 %11
  %14:v4.i8 = load cta relaxed %12
  %21:i8 = extract 2 %14
  %22:i32 = cvt false false false rne false false %21
  %23:pred = isspace local %13
  %15:i32 = select %23 %22 %5",
    );
    m.kernels[0].layout.local = 4;
    let case = guarded(&(0..97).collect::<Vec<_>>());
    let r = evaluate_wave64(&m, None, &case, FloatMode::G13, false).expect("per-lane scratch");
    assert_eq!((r.stats.waves, r.stats.partial_waves), (2, 1));
    let req = m.kernels[0].requirements(FloatMode::G13).expect("valid");
    use kir_eval::capability::TargetEnvironment;
    for target in [TargetEnvironment::g13(), TargetEnvironment::wave64_model()] {
        assert!(!target.assess(&req, Some(case.launch())).supported());
    }
}

#[test]
fn generic_memory_checks_tags_bounds_and_alignment() {
    for (offset, reason) in [
        ("0x8000000000000000", "invalid generic pointer tag"),
        ("0x2000000000000000", "out-of-bounds shared load"),
        ("0x1", "misaligned access"),
    ] {
        let m = kernel(&format!(
            "  %9:i64 = const {offset}
  %10:ptr.generic = address %9
  %15:i32 = load gpu relaxed %10"
        ));
        let err =
            evaluate_wave64(&m, None, &guarded(&[0]), FloatMode::Ptx, false).expect_err(reason);
        assert_eq!(err.stage, "wave64");
        assert!(err.message.contains(reason), "{err:?}");
    }
}

#[test]
fn module_bindings_separate_constants_globals_and_dynamic_buffers() {
    let m: Module = kernel(
        "  %9:ptr.global = address %0
  %10:ptr.const = address %0
  %11:i32 = load gpu relaxed %9
  %12:i32 = load gpu relaxed %10
  %15:i32 = alu add false false rne false false %11 %12
  = store gpu relaxed %9 %15",
    )
    .to_string()
    .replace(
        "block ^0",
        "data global acc 0 4 4 03000000\ndata const bias 0 4 4 04000000\nblock ^0",
    )
    .parse()
    .expect("module");
    let override_case = load_case(
        r#"{
        "globals":{"acc":{"u32":[100]}}, "constants":{"bias":{"u32":[23]}},
        "bufs":{"out":{"zeros":4}}, "params":[{"buf":"out"}],
        "check_globals":{"acc":{"u32":[123]}}, "check":{"buf":"out","u32":[123]}
    }"#,
    )
    .expect("bindings");
    for (case, expected) in [(override_case, 123_u32), (guarded(&[7]), 7)] {
        let r = evaluate_wave64(&m, None, &case, FloatMode::G13, true).expect("module comparison");
        assert_eq!(r.globals.len(), 256);
        assert_eq!(r.globals[..4], expected.to_le_bytes());
        assert!(r.globals[4..].iter().all(|&b| b == 0));
        assert_eq!(r.output.len(), case.initial_memory().len());
    }
}

#[test]
fn direct_entry_leaves_sibling_globals_untouched() {
    let mut m = kernel("  %15:i32 = special tid.x");
    let mut sibling: Module = "kir 1
kernel sibling 0 0 0
data global unrelated 0 4 4 78563412
block ^0
  ret
end"
    .parse()
    .expect("sibling");
    m.kernels.append(&mut sibling.kernels);
    let case = guarded(&[0, 1]);
    let r = evaluate_wave64(&m, Some("probe"), &case, FloatMode::G13, true).expect("direct kernel");
    assert_eq!(&r.globals[..4], &[0x78, 0x56, 0x34, 0x12]);
}

#[test]
fn a_generic_pointer_cannot_write_into_constant_storage() {
    let m = kernel(
        "  %9:ptr.const = address %0
  %10:ptr.generic = spacecast %9
  = store gpu relaxed %10 %3
  %15:i32 = special tid.x",
    );
    let err = evaluate_wave64(&m, None, &guarded(&[0]), FloatMode::Ptx, false)
        .expect_err("read-only storage");
    assert_eq!(err.stage, "wave64");
    assert!(err.message.contains("store to const memory"));
}

#[test]
fn wide_values_round_trip_and_copy_to_shared_memory() {
    let mut m = kernel(
        "  %9:ptr.global = address %2
  %10:ptr.shared = address %8
  %11:v4.i32 = pack %8 %7 %6 %5
  = store gpu relaxed %9 %11
  = async_copy 16 full %10 %9
  = async_commit
  = async_wait 0
  %12:v4.i32 = load cta relaxed %10
  %15:i32 = extract 2 %12",
    );
    m.kernels[0].layout.shared = 16;
    let case = load_case(
        r#"{
        "bufs":{"out":{"zeros":16}}, "params":[{"buf":"out"}],
        "check":{"buf":"out","u32":[31,1,31,4294967295]}
    }"#,
    )
    .expect("one vector");
    evaluate_wave64(&m, None, &case, FloatMode::G13, true).expect("16-byte copy");
}

#[test]
fn serialized_atomics_count_both_waves_and_reject_external_scopes() {
    let mut m = kernel(
        "  %9:ptr.shared = address %8
  %10:i32 = atomic add false cta relaxed %9 %7
  = barrier sync false true %8
  %15:i32 = load cta relaxed %9",
    );
    m.kernels[0].layout.shared = 4;
    let case = guarded(&[65; 65]);
    evaluate_wave64(&m, None, &case, FloatMode::G13, false).expect("two waves");
    for order in ["acquire", "release", "acq_rel"] {
        let ordered = m
            .to_string()
            .replace("cta relaxed %9 %7", &format!("cta {order} %9 %7"))
            .parse()
            .expect("ordered RMW");
        let r = evaluate_wave64(&ordered, None, &case, FloatMode::G13, false)
            .expect("one serial ordering");
        assert_eq!(r.stats.ordered_accesses, 2);
    }
    for scope in ["sys", "cluster"] {
        let outside = m
            .to_string()
            .replace("cta relaxed %9 %7", &format!("{scope} acquire %9 %7"))
            .parse()
            .expect("external scope");
        let err = evaluate_wave64(&outside, None, &case, FloatMode::G13, false)
            .expect_err("no external synchronization");
        assert_eq!(err.stage, "wave64_requirements");
    }
}

#[test]
fn volatile_loads_are_reissued_and_fences_preserve_program_order() {
    let m = kernel(
        "  %9:ptr.global = address %2
  = store gpu release %9 %6
  = fence gpu acq_rel
  %10:i32 = load gpu acquire %9
  %11:i32 = load gpu volatile %9
  = store gpu volatile %9 %7
  = fence cta sc
  %12:i32 = load gpu volatile %9
  %13:i32 = alu add false false rne false false %10 %11
  %15:i32 = alu add false false rne false false %13 %12",
    );
    let r = evaluate_wave64(&m, None, &guarded(&[63]), FloatMode::G13, true).expect("31 + 31 + 1");
    assert_eq!(
        (
            r.stats.ordered_accesses,
            r.stats.volatile_accesses,
            r.stats.fences
        ),
        (2, 3, 2)
    );
    let req = m.kernels[0].requirements(FloatMode::G13).expect("verified");
    use kir_eval::capability::{Emulation, Support, TargetEnvironment};
    let report = TargetEnvironment::wave64_simulator(FloatMode::G13).assess(&req, None);
    assert!(
        report
            .decisions
            .iter()
            .any(|d| d.support == Support::Emulated(Emulation::SerializedMemory))
    );
    assert!(!TargetEnvironment::g13().assess(&req, None).supported());
}

#[test]
fn match_any_and_all_use_warp_local_keys_and_partial_members() {
    let m = kernel(
        "  %9:i32 = alu and false false rne false false %3 %7
  %10:i64 = cvt false false false rne false false %9
  %11:i32 = match false %10 %5
  %12:i32 %13:pred = match true %10 %5
  %14:i32 = alu xor false false rne false false %11 %12
  %15:i32 = select %13 %8 %14",
    );
    let mut expected = [0; 65];
    for pair in expected[..64].as_chunks_mut::<2>().0 {
        *pair = [0x5555_5555, 0xaaaa_aaaa];
    }
    let result =
        evaluate_wave64(&m, None, &guarded(&expected), FloatMode::Ptx, false).expect("key groups");
    assert_eq!(result.stats.matches, 4);
}

#[test]
fn workgroup_votes_include_partial_waves_and_validate_dynamic_ids() {
    let m = kernel(
        "  %9:pred = cmp eq false false %4 %8
  %10:i32 = barrier popc false true %7 %9
  %11:pred = barrier and false false %7 %9
  %12:pred = barrier or false true %7 %9
  %13:i32 = select %11 %5 %10
  %15:i32 = select %12 %13 %8",
    );
    let result = evaluate_wave64(&m, None, &guarded(&[3; 65]), FloatMode::Ptx, false)
        .expect("three logical warps");
    assert_eq!(result.stats.workgroup_barriers, 3);
    let split = kernel(
        "  %9:i32 = special warpid
  = barrier sync false true %9
  %15:i32 = special tid.x",
    );
    let err = evaluate_wave64(&split, None, &guarded(&[0; 65]), FloatMode::Ptx, false)
        .expect_err("split ID");
    assert!(err.message.contains("inconsistent workgroup barrier ID"));
}

#[test]
fn structured_sum_selects_width_and_preserves_wrapping_arithmetic() {
    use kir::builder::{SubgroupSum, SubgroupWidth};
    for (physical, policy, width) in [
        (32, SubgroupWidth::Native, 32),
        (64, SubgroupWidth::Logical32, 32),
        (64, SubgroupWidth::Native, 64),
    ] {
        let plan = SubgroupSum::plan(policy, physical, 128).expect("plan");
        assert_eq!(plan.width(), width);
        let input: Vec<u32> = (0..256)
            .map(|i| if i % 32 == 0 { u32::MAX } else { i })
            .collect();
        let mut expected = Vec::new();
        for group in input.chunks(width as usize) {
            let sum = group.iter().copied().fold(0_u32, u32::wrapping_add);
            expected.extend(std::iter::repeat_n(sum, group.len()));
        }
        let case = load_case(&format!(
            r#"{{
            "grid":[2,1,1],"block":[128,1,1],"buffer_guards":true,
            "bufs":{{"x":{{"u32":{input:?}}},"y":{{"zeros":1024}}}},
            "params":[{{"buf":"x"}},{{"buf":"y"}}],"check":{{"buf":"y","u32":{expected:?}}}
        }}"#
        ))
        .expect("sum");
        let program = plan.expand().expect("verified expansion");
        assert!(!program.is_pointwise());
        let r = evaluate_wave64(program.module(), None, &case, FloatMode::G13, true)
            .expect("sum agrees across engines");
        assert_eq!(r.stats.workgroup_barriers, if width == 64 { 2 } else { 0 });
    }
    for (physical, threads) in [(16, 64), (64, 96), (32, 0), (64, 1088)] {
        assert!(SubgroupSum::plan(SubgroupWidth::Native, physical, threads).is_err());
    }
}

#[test]
fn textures_and_surfaces_are_bounded_by_their_own_buffers() {
    let probe = |body: &str| -> Module {
        kernel(&format!(
            "  %9:i64 = const 0x8
  %10:ptr.param = address %9
  %11:i64 = load gpu relaxed %10
{body}"
        ))
        .to_string()
        .replace(
            "kernel probe 0 0 8\nparam out i64 0 8",
            "kernel probe 0 0 16\nparam out i64 0 8\nparam image i64 8 8",
        )
        .parse()
        .expect("two buffers")
    };
    let texture = probe(
        "  %12:v4.i32 = sample tex.1d.v4.u32.s32 %11 %3
  %15:i32 = extract 0 %12",
    );
    let surface = probe(
        "  %12:ptr.global = surface_address 4 %11 %8 %8 %8
  %15:i32 = load gpu relaxed %12",
    );
    let case = |image: &str, expected: &[u32]| {
        load_case(&format!(
            r#"{{
          "block":[65,1,1],"buffer_guards":true,
          "bufs":{{"image":{image},"out":{{"zeros":260}}}},
          "params":[{{"buf":"out"}},{{"buf":"image"}}],
          "check":{{"buf":"out","u32":{expected:?}}}
        }}"#
        ))
        .expect("image case")
    };
    let mut expected = [17; 65];
    expected[0] = 9;
    let tex = case(
        r#"{"texture":{"shape":[2],"rgba_u32":[9,1,2,3,17,4,5,6]}}"#,
        &expected,
    );
    let r = evaluate_wave64(&texture, None, &tex, FloatMode::G13, true).expect("clamped tail");
    assert_eq!(r.stats.texture_samples, 2);
    let surf = case(r#"{"surface":{"shape":[4],"bytes":[42,0,0,0]}}"#, &[42; 65]);
    let r = evaluate_wave64(&surface, None, &surf, FloatMode::G13, true).expect("surface read");
    assert_eq!(r.stats.surface_addresses, 2);
    for (m, header) in [
        (
            &texture,
            kir::texture::header(&[2], kir::texture::UINT, 8).expect("texture"),
        ),
        (
            &surface,
            kir::texture::surface_header(&[4], 4).expect("surface"),
        ),
    ] {
        // A valid header without payload must not consume the trailing guard.
        let short = case(&format!(r#"{{"u32":{header:?}}}"#), &[0; 65]);
        let err = evaluate_wave64(m, None, &short, FloatMode::Ptx, false).expect_err("truncated");
        assert_eq!(err.stage, "wave64");
    }
}

#[test]
fn shared_budget_counts_dynamic_bytes_and_late_allocation_boundaries() {
    use kir_eval::capability::{TargetEnvironment, WAVE64_SIM_SHARED_BYTES};
    let mut m = kernel(
        "  %9:i32 = const 0x17ffc
  %10:ptr.shared = address %9
  = store cta relaxed %10 %6
  %15:i32 = load cta relaxed %10",
    );
    m.kernels[0].layout.shared = 4;
    let case = guarded(&[31]);
    let launch = Launch {
        dynamic_shared: WAVE64_SIM_SHARED_BYTES - 4,
        ..case.launch()
    };
    let result = evaluate_wave64(&m, None, &case.with_launch(launch), FloatMode::G13, false)
        .expect("last word in 96 KiB");
    assert_eq!(result.stats.shared_bytes, 96 * 1024);
    let req = m.kernels[0].requirements(FloatMode::G13).expect("valid");
    for profile in [TargetEnvironment::g13(), TargetEnvironment::wave64_model()] {
        assert!(!profile.assess(&req, Some(launch)).supported());
    }
    for size in [launch.dynamic_shared + 1, usize::MAX] {
        let large = case.with_launch(Launch {
            dynamic_shared: size,
            ..launch
        });
        let err = evaluate_wave64(&m, None, &large, FloatMode::G13, false)
            .expect_err("oversize or overflow");
        assert_eq!(err.stage, "wave64_requirements");
    }
}

#[test]
fn reserved_scratch_requires_disjoint_user_memory() {
    use kir::ir::{BARRIER_WORD, RESERVED_SHARED_1};
    let mut m = kernel(
        "  %9:i32 = special reserved_smem_offset_1
  %10:ptr.shared = address %9
  = store cta relaxed %10 %6
  %15:i32 = load cta relaxed %10",
    );
    let case = guarded(&[31]);
    m.kernels[0].layout.shared = RESERVED_SHARED_1;
    let r = evaluate_wave64(&m, None, &case, FloatMode::G13, true).expect("reserved KiB");
    assert_eq!(r.stats.shared_bytes, 32768);
    let overlap = case.with_launch(Launch {
        dynamic_shared: 4,
        ..case.launch()
    });
    let err =
        evaluate_wave64(&m, None, &overlap, FloatMode::G13, false).expect_err("scratch overlap");
    assert_eq!(err.stage, "wave64_requirements");
    assert!(err.message.contains("reserved"));
    let mut vote = kernel(
        "  %9:pred = cmp eq false false %3 %8
  %15:i32 = barrier popc false true %8 %9",
    );
    vote.kernels[0].layout.shared = BARRIER_WORD;
    let err = evaluate_wave64(&vote, None, &overlap, FloatMode::G13, false)
        .expect_err("reduction word overlap");
    assert_eq!(err.stage, "wave64_requirements");
}

#[test]
fn matching_out_of_bounds_writes_fail_even_without_a_named_expectation() {
    let m = kernel("  %15:i32 = special tid.x");
    // The second lane writes to the trailing guard in both engines.
    let case = load_case(
        r#"{"block":[2,1,1],"buffer_guards":true,"bufs":{"out":{"zeros":4}},"params":[{"buf":"out"}]}"#,
    )
    .expect("one word");
    let err = evaluate_wave64(&m, None, &case, FloatMode::Ptx, false)
        .expect_err("identical guard corruption");
    assert_eq!(err.stage, "wave64_diff");
    assert!(err.message.contains("guard"));
}

#[test]
fn divergent_rendezvous_bad_masks_and_exhausted_budgets_are_errors() {
    let module = kir::ptx::lower(include_str!("../../../examples/ptx/split_warp_barrier.ptx"))
        .expect("split");
    let case = load_case(include_str!(
        "../../../examples/ptx/split_warp_barrier.case.json"
    ))
    .expect("pair");
    let err =
        evaluate_wave64(&module, None, &case, FloatMode::Ptx, false).expect_err("split sites");
    assert_eq!(err.stage, "wave64");
    assert!(err.message.contains("one site"));
    let case = guarded(&[0; 64]);
    for body in [
        "  %15:i32 = redux add false %3 %8",
        "  %9:pred = cmp eq false false %4 %8
  %10:i32 = select %9 %5 %7
  %15:i32 = vote ballot %9 %10",
    ] {
        let err = evaluate_wave64(&kernel(body), None, &case, FloatMode::Ptx, false)
            .expect_err("bad mask");
        assert_eq!(err.stage, "wave64");
        assert!(err.message.contains("mask"));
    }
    let short = case.with_launch(Launch {
        step_limit: 1,
        ..case.launch()
    });
    let err = evaluate_wave64(
        &kernel("  %15:i32 = special tid.x"),
        None,
        &short,
        FloatMode::Ptx,
        false,
    )
    .expect_err("budget");
    assert!(err.message.contains("budget"));
}
