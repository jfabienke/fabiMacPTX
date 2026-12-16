use super::{Arg, Compiler, Launch, Library, input};

const POINTWISE: &str = include_str!("../../../examples/air/pointwise.ll");

fn library(src: &str) -> Library {
    Library {
        module: input::load(src.as_bytes(), 0).expect("valid AIR"),
        compiler: Compiler::default(),
    }
}

fn launch() -> Launch {
    Launch {
        block: [32, 1, 1],
        ..Default::default()
    }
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
    for (offset, mode) in [(1, 0), (768, 0), (764, 0), (512, 1), (512, 2), (512, 3)] {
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
