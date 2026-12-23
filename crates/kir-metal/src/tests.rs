use super::{Arg, Compiler, Launch, Library, input};

const POINTWISE: &str = include_str!("../../../examples/air/pointwise.ll");

fn library(src: &str) -> Library {
    Library {
        module: input::load(src.as_bytes(), 0).expect("valid AIR"),
        compiler: Compiler::default(),
        #[cfg(all(target_os = "macos", feature = "live-iogpu"))]
        replay: Default::default(),
    }
}

fn launch() -> Launch {
    Launch {
        block: [32, 1, 1],
        ..Default::default()
    }
}

#[test]
fn missing_capture_does_not_report_completion() {
    let mut timing = super::Timing {
        end_ns: 37,
        ..Default::default()
    };
    // SAFETY: Null handles are rejected before use. timing is a separate,
    // aligned and writable record for the duration of this call.
    assert!(!unsafe { super::kir_air_plan_run(std::ptr::null(), 1, &mut timing) });
    // SAFETY: Releasing a null handle is a no-op.
    unsafe { super::kir_air_plan_release(std::ptr::null_mut()) };
    assert_eq!(timing.end_ns, 37);
    assert!(timing.plan.is_null());
}

#[test]
fn shared_offsets_cache_code_but_never_results() {
    let lib = library(POINTWISE);
    let mut arena = vec![0u8; 768];
    let bindings = [Arg::Offset(0), Arg::Offset(256), Arg::Offset(512)];
    for n in [1.0_f32, 7.0] {
        arena[..4].copy_from_slice(&n.to_le_bytes());
        arena[256..260].copy_from_slice(&2_f32.to_le_bytes());
        let mut expected = arena.clone();
        expected[512..516].copy_from_slice(&(n + 2.).to_le_bytes());
        let t = lib
            .execute(1, launch(), &mut arena, &bindings, 0)
            .expect("vec_add");
        assert_eq!((t.start_ns, t.end_ns), (0, 0));
        assert_eq!(arena, expected);
    }
    assert_eq!(lib.compiler.stats().compile_hits, 1);
    assert_eq!(lib.compiler.stats().compile_misses, 1);
}

#[test]
fn failed_bindings_and_unreviewed_launches_cannot_publish_output() {
    let lib = library(POINTWISE);
    let mut arena = vec![0; 768];
    arena[0..4].copy_from_slice(&1_f32.to_le_bytes());
    let saved = arena.clone();
    for (offset, mode) in [
        (1, 0),
        (768, 0),
        (764, 0),
        (512, 1),
        (512, 2),
        (512, 3),
        (512, 4),
        (512, 5),
    ] {
        let args = [Arg::Offset(0), Arg::Offset(256), Arg::Offset(offset)];
        assert!(lib.execute(1, launch(), &mut arena, &args, mode).is_err());
        assert_eq!(arena, saved);
    }
    assert!(lib.execute(0, launch(), &mut arena, &[], 0).is_err());
    assert!(lib.execute(1, launch(), &mut arena, &[], 0).is_err());
}

#[test]
fn indexed_constant_pointer_is_read_only_and_preserves_its_address_space() {
    let src = POINTWISE.replacen("!\"air.buffer_size\", i32 4, ", "", 1)
        .replace("  %9 = load float, ptr addrspace(2) %2,",
                 "  %idx = getelementptr inbounds float, ptr addrspace(2) %2, i64 1\n  %9 = load float, ptr addrspace(2) %idx,");
    let lib = library(&src);
    let mut arena = vec![0; 512];
    arena[..4].copy_from_slice(&3_f32.to_le_bytes());
    let mut coefficients = [0; 8];
    coefficients[4..].copy_from_slice(&4_f32.to_le_bytes());
    let n = 1_u32.to_le_bytes();
    let args = [
        Arg::Offset(0),
        Arg::Offset(256),
        Arg::Bytes(&coefficients),
        Arg::Bytes(&n),
    ];
    lib.execute(2, launch(), &mut arena, &args, 0)
        .expect("indexed scalar");
    assert_eq!(&arena[256..260], &12_f32.to_le_bytes());
    for bad in [
        src.replace("ptr addrspace(2) %2, i64 1", "ptr addrspace(1) %2, i64 1"),
        src.replace("ptr addrspace(2) %idx,", "ptr addrspace(1) %idx,"),
        src.replace(
            "  %10 = zext i32 %4",
            "  store float %9, ptr addrspace(2) %idx, align 4\n  %10 = zext i32 %4",
        ),
    ] {
        assert_ne!(src, bad);
        assert!(input::load(bad.as_bytes(), 0).is_err());
    }
}

#[test]
fn invalid_libraries_are_rejected() {
    assert!(input::load(b"kir 1\n", 0).is_err());
    assert!(input::load(b"MTLB", 2).is_err());
    assert!(input::load(POINTWISE.as_bytes(), 9).is_err());
}

#[test]
fn compile_only_reproduces_evaluated_code_and_relocations() {
    use agx_codegen::{FpPolicy, OptLevel, ScoreboardPolicy};
    use kir_eval::ArenaArg;
    let lib = library(POINTWISE);
    let memory = vec![0; 768];
    let name = &lib.module.kernels[0].name;
    let mut args = [
        ArenaArg::Offset(0),
        ArenaArg::Offset(256),
        ArenaArg::Offset(512),
    ];
    let opt = OptLevel::O3 {
        schedule: None,
        fp_policy: FpPolicy::Strict,
        scoreboard: ScoreboardPolicy::BatchSlotZero,
    };
    let (built, binding) = lib
        .compiler
        .compile_arena(&lib.module, name, launch(), memory.len(), &args, opt)
        .expect("flat launch");
    let reference = Compiler::default()
        .evaluate_arena(&lib.module, name, launch(), memory.clone(), &args, opt)
        .expect("differential launch");
    assert_eq!(built.silicon, reference.metrics.silicon);
    assert_eq!(binding.0, reference.uniforms.0);
    assert_eq!(binding.1, reference.uniforms.1);
    assert!(binding.2.is_none());
    args[1] = ArenaArg::Offset(memory.len());
    assert!(
        lib.compiler
            .compile_arena(&lib.module, name, launch(), memory.len(), &args, opt)
            .is_err()
    );
}

#[cfg(feature = "o3-immediates")]
#[test]
fn split_proofs_cover_every_reviewed_scaling_launch_and_bind_native_code() -> Result<(), String> {
    use agx_codegen::{FpPolicy, OptLevel, ScoreboardPolicy, access::prove_xyz_access};
    use kir_eval::ArenaArg;
    let lib = library(include_str!(
        "../../../benchmarks/cuda/workloads/scaling.ll"
    ));
    let opt = OptLevel::O3 {
        schedule: None,
        fp_policy: FpPolicy::Strict,
        scoreboard: ScoreboardPolicy::BatchSlotZero,
    };
    let mut count = 0;
    for pin in include_str!("pins.txt").lines() {
        let (label, size) = pin
            .split_whitespace()
            .next()
            .expect("pin key")
            .rsplit_once('-')
            .expect("size");
        let n = size.parse::<u32>().expect("elements");
        let (kernel, groups, width, elements) = match label {
            "gemm" => (label, n * n / 256, n, n * n),
            "gemm4" => (label, n * n / 1024, n, n * n),
            "batch_sum" => ("row_sum", n / 256, 256, n),
            "row_sum" => (label, 1, n, n),
            "VecAdd_kernel" => (label, n / 256, n - 11, n),
            "fma_serial" | "fma_four" => (label, n / 256, n, n),
            _ => return Err(format!("missing layout for {label}")),
        };
        let launch = Launch {
            block: [256, 1, 1],
            grid: [groups, 1, 1],
            ..Default::default()
        };
        let payload = elements as usize * 4;
        let output = if kernel == "row_sum" {
            groups as usize * 4
        } else {
            payload
        };
        let (x, y, z) = (256, 768 + payload, 1280 + 2 * payload);
        let args = [
            ArenaArg::Offset(x),
            ArenaArg::Offset(y),
            ArenaArg::Offset(z),
            ArenaArg::Word(width),
        ];
        let (mut metrics, binding) = lib
            .compiler
            .compile_arena(&lib.module, kernel, launch, z + output + 256, &args, opt)
            .expect("compile");
        let bounds = prove_xyz_access(
            &metrics.tier1_binary,
            &metrics.silicon,
            &binding.0,
            groups,
            256,
        )
        .ok_or_else(|| format!("no bounds for {label}-{n}"))?;
        let extent = payload as u64;
        assert_eq!(bounds.read_x, extent);
        assert_eq!(bounds.read_y, if kernel == "row_sum" { 0 } else { extent });
        assert_eq!(bounds.write_z, output as u64);
        assert!(!bounds.fits([extent, extent, output as u64 - 1]));
        metrics.silicon.code[0] ^= 1;
        assert!(
            prove_xyz_access(
                &metrics.tier1_binary,
                &metrics.silicon,
                &binding.0,
                groups,
                256
            )
            .is_none()
        );
        count += 1;
    }
    assert_eq!(count, 23);
    Ok(())
}
