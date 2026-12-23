// SPDX-License-Identifier: MIT OR Apache-2.0
use kir::ir::{Alu, Module, Op, Shuffle, Vote};
use kir_runtime::capability::{Emulation, Support, TargetEnvironment, WarpBarriers};
use kir_runtime::{FloatMode, Launch, launch_1d};

const SAXPY: &str = include_str!("../../../examples/kir/saxpy.kir");
const WARPS: &str = include_str!("../../../examples/kir/logical_warps.kir");

#[test]
fn explicit_fma_and_requested_numerics_are_independent_of_subgroup_width() {
    let m: Module = SAXPY.parse().expect("saxpy");
    let kernel = &m.kernels[0];
    let g13 = TargetEnvironment::g13();
    let wave = TargetEnvironment::wave64_model();
    let req = kernel
        .requirements(FloatMode::G13)
        .expect("G13 requirements");
    assert_eq!(req.logical_width(), None);
    assert!(g13.assess(&req, None).supported());
    assert!(!wave.assess(&req, None).supported());
    let ptx = kernel
        .requirements(FloatMode::Ptx)
        .expect("PTX requirements");
    assert!(!g13.assess(&ptx, None).supported());
    assert!(wave.assess(&ptx, Some(launch_1d(2, 8))).supported());

    let no_fma = TargetEnvironment {
        fused_f32: false,
        ..wave
    };
    let report = no_fma.assess(&ptx, None);
    let rejected: Vec<_> = report
        .decisions
        .iter()
        .filter(|d| matches!(d.support, Support::Unsupported(_)))
        .collect();
    assert_eq!(rejected.len(), 1);
    assert!(matches!(
        rejected[0].requirement.operation.op,
        Op::Alu { kind: Alu::Fma, .. }
    ));
    assert_eq!(rejected[0].requirement.sites[0].block, 1);
    assert_eq!(m.to_string(), SAXPY);
}

#[test]
fn wave64_requires_opt_in_complete_waves_and_enough_temporaries() {
    let m: Module = WARPS.parse().expect("warps");
    let req = m.kernels[0].requirements(FloatMode::Ptx).expect("verified");
    let wave = TargetEnvironment::wave64_model();
    let full = Some(Launch {
        block: [16, 4, 1],
        ..Launch::default()
    });
    assert_eq!(req.logical_width(), Some(32));
    let native = TargetEnvironment::g13().assess(&req, full);
    assert!(
        native
            .decisions
            .iter()
            .all(|d| d.support == Support::Native)
    );
    let report = wave.assess(&req, full);
    assert!(report.supported());
    assert_eq!(report.peak_emulation_words, 2);
    let strategies: Vec<_> = report
        .decisions
        .iter()
        .filter_map(|d| match d.support {
            Support::Emulated(e) => Some(e),
            _ => None,
        })
        .collect();
    assert_eq!(
        strategies,
        [
            Emulation::LaneModulo32,
            Emulation::SelectBallotHalf,
            Emulation::RebaseBroadcast
        ]
    );
    for launch in [None, Some(launch_1d(1, 32)), Some(launch_1d(1, 65))] {
        assert!(!wave.assess(&req, launch).supported());
    }
    for profile in [
        TargetEnvironment {
            partition_wave64: false,
            ..wave
        },
        TargetEnvironment {
            emulation_words: 1,
            ..wave
        },
        TargetEnvironment {
            physical_width: 16,
            ..wave
        },
    ] {
        assert!(!profile.assess(&req, full).supported());
    }
}

#[test]
fn wave64_rejects_dynamic_or_incomplete_membership_and_unproven_broadcasts() {
    for source in [
        WARPS.replace("const 0xffffffff", "special tid.x"),
        WARPS.replace("const 0xffffffff", "const 0x7fffffff"),
        WARPS.replace("idx %6 %12", "idx %6 %7"),
        WARPS.replace("const 0x1f", "const 0x0f"),
    ] {
        let m: Module = source.parse().expect("valid KIR");
        let req = m.kernels[0].requirements(FloatMode::Ptx).expect("verified");
        let report = TargetEnvironment::wave64_model().assess(&req, Some(launch_1d(1, 64)));
        assert!(report.decisions.iter().any(|d| matches!(
            d.requirement.operation.op,
            Op::Vote(Vote::Ballot) | Op::Shuffle(Shuffle::Idx)
        ) && matches!(d.support, Support::Unsupported(_))));
    }
}

#[test]
fn split_warp_requires_cross_site_progress_in_target_profile() {
    let m = kir::ptx::lower(include_str!("../../../examples/ptx/split_warp_barrier.ptx"))
        .expect("split warp");
    let kernel = &m.kernels[0];
    let req = kernel.requirements(FloatMode::G13).expect("verified");
    let g13 = TargetEnvironment::g13();
    let launch = Some(launch_1d(1, 2));
    let report = g13.assess(&req, launch);
    let barrier = report
        .decisions
        .iter()
        .find(|d| *d.requirement.operation.op == Op::WarpBarrier)
        .expect("barrier");
    assert!(matches!(barrier.support, Support::Unsupported(_)));
    assert_eq!(barrier.requirement.sites.len(), 2);
    let across = TargetEnvironment {
        name: "cross-site-model",
        warp_barriers: WarpBarriers::AcrossSites,
        ..g13
    };
    assert!(across.assess(&req, launch).supported());
}

#[test]
fn sequential_barriers_after_reconvergence_are_distinct_phases() {
    let source = "kir 1
kernel phases 0 0 0
block ^0
  %0:i32 = const 0xffffffff
  %1:i32 = special tid.x
  %2:pred = cmp eq false false %0 %1
  cond %2 ^1 | ^2
block ^1
  br ^3
block ^2
  br ^3
block ^3
  = warpbarrier %0
  br ^4
block ^4
  = warpbarrier %0
  ret
end";
    let m: Module = source.parse().expect("verified join");
    let k = &m.kernels[0];
    let req = k.requirements(FloatMode::G13).expect("two phases");
    assert!(req.possible_split_barrier().is_none());
    assert!(TargetEnvironment::g13().assess(&req, None).supported());
    agx_codegen::validate_g13_capabilities(k).expect("two sequential fences");
}

#[test]
fn unsupported_memory_semantics_and_unknown_ops_do_not_pass_by_default() {
    for source in [
        SAXPY.replace("load gpu relaxed", "load gpu acquire"),
        SAXPY.replace("store gpu relaxed", "store sys relaxed"),
        SAXPY.replace("store gpu relaxed", "store gpu volatile"),
        SAXPY.replace(
            "= store gpu relaxed %24 %26",
            "= opaque mma.unknown global %24",
        ),
        SAXPY.replace("fma false false rne", "fma false false rz"),
    ] {
        let m: Module = source.parse().expect("well typed");
        let req = m.kernels[0].requirements(FloatMode::G13).expect("verified");
        assert!(!TargetEnvironment::g13().assess(&req, None).supported());
    }
    let mut invalid: Module = SAXPY.parse().expect("saxpy");
    invalid.kernels[0].blocks[0].insts.remove(0);
    assert!(invalid.kernels[0].requirements(FloatMode::Ptx).is_err());
}

#[test]
fn grid_dimensions_reserve_exactly_three_words_in_the_direct_g13_abi() {
    let source = "kir 1
kernel grid 0 0 100
block ^0
  %0:i32 = special nctaid.y
  %1:i32 = special nctaid.z
  ret
end";
    let mut m: Module = source.parse().expect("verified grid kernel");
    let g13 = TargetEnvironment::g13();
    let kernel = &mut m.kernels[0];
    for bytes in [100, 101, 112, usize::MAX] {
        kernel.layout.param = bytes;
        let req = kernel
            .requirements(FloatMode::G13)
            .expect("grid requirements");
        let report = g13.assess(&req, None);
        assert_eq!(report.grid_size_bytes, 12);
        assert_eq!(report.supported(), bytes <= 100);
        assert_eq!(report.supported(), !agx_codegen::indirect_params(kernel));
    }
}
