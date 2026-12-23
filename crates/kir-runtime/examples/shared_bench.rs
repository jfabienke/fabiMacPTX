//! Offline driver for benchmarks/shared. No benchmark dependencies in the runtime.
#[path = "shared/evidence.rs"]
mod evidence;
#[path = "shared/fixtures.rs"]
mod fixtures;

use agx_codegen::{FpPolicy, LoweredSiliconKernel, OptLevel, classify_inst_mix};
use amd_codegen::general::{ReusableProgram, compile_reusable};
use amd_isa::{AmdInst, AmdTarget, decode_program};
use fixtures::Case;
use kir::ir::{Kernel, Module};
use kir_runtime::g13;
use std::{env, fs, path::Path, time::Instant};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

enum Program {
    G13(Box<LoweredSiliconKernel>),
    Cdna(Box<ReusableProgram>),
}

impl Program {
    fn compile(target: &str, kernel: &Kernel, block: [u32; 3]) -> Result<Self> {
        let amd = match target {
            "g13" => {
                return Ok(Self::G13(Box::new(g13::compile(
                    kernel,
                    OptLevel::O3 {
                        schedule: None,
                        fp_policy: FpPolicy::Strict,
                        scoreboard: Default::default(),
                    },
                )?)));
            }
            "gfx942" => AmdTarget::mi300x(),
            "gfx950" => AmdTarget::mi350x(),
            _ => return Err("unknown target".into()),
        };
        Ok(Self::Cdna(Box::new(compile_reusable(kernel, amd, block)?)))
    }

    // G13 simulation executes Tier 1. Only the AMD simulator decodes the native object.
    fn images(&self) -> (&[u8], &[u8], &[u8]) {
        match self {
            Self::G13(p) => (
                &p.silicon.code,
                &p.silicon.usc_descriptor,
                &p.tier1.binary.code,
            ),
            Self::Cdna(p) => (p.artifact().hsaco_bytes(), &[], p.artifact().hsaco_bytes()),
        }
    }

    fn execute(&self, c: &Case) -> Result<Vec<u8>> {
        let mut image = c.input.clone();
        match self {
            Self::G13(p) => {
                let t = &p.tier1;
                let u = g13::uniforms_for_launch(
                    &c.params,
                    t.uniform_regs,
                    t.ntid_uniform_base,
                    c.launch,
                )?;
                Ok(g13::simulate(
                    &t.binary,
                    c.launch,
                    c.kernel
                        .shared_allocation(c.launch.dynamic_shared)
                        .ok_or("invalid shared size")?,
                    &u,
                    &c.pointer_offsets,
                    image,
                )?)
            }
            Self::Cdna(p) => {
                p.simulate(c.launch, &c.params, &mut image, &[], &c.allocations)?;
                Ok(image)
            }
        }
    }

    fn counters(&self) -> Result<String> {
        Ok(match self {
            Self::G13(p) => {
                let m = classify_inst_mix(&p.tier1.binary)?;
                let s = &p.silicon;
                format!(
                    r#"{{"code_bytes":{},"gprs":{},"scratch_stride":{},"spills":null,"loads":{},"waits":{}}}"#,
                    s.code.len(),
                    s.gpr_count,
                    s.scratch_stride,
                    m.dev_ld,
                    m.wait
                )
            }
            Self::Cdna(p) => {
                let a = p.artifact();
                let r = a.report();
                let i = a.hsaco_info();
                let code = &a.hsaco_bytes()[i.code_file_offset..][..i.code_bytes];
                let loads = decode_program(a.target().arch(), code)?
                    .iter()
                    .filter(|inst| {
                        matches!(
                            inst,
                            AmdInst::GlobalLoadU32 { .. }
                                | AmdInst::GlobalLoadU32x2 { .. }
                                | AmdInst::GlobalLoadU32x4 { .. }
                                | AmdInst::GlobalLoadU16 { .. }
                                | AmdInst::GlobalLoadU8 { .. }
                                | AmdInst::GlobalLoadLdsX4 { .. }
                                | AmdInst::GlobalAtomic { .. }
                        )
                    })
                    .count();
                format!(
                    r#"{{"code_bytes":{},"sgprs":{},"vgprs":{},"spills":{},"loads":{},"waits":{}}}"#,
                    r.code_bytes, r.sgpr_count, r.vgpr_count, r.spill_count, loads, r.wait_count
                )
            }
        })
    }
}

fn main() -> Result<()> {
    let args: Vec<_> = env::args().skip(1).collect();
    let [name, target, trials, dir] = args.as_slice() else {
        return Err("expected FIXTURE TARGET TRIALS OUTPUT_DIRECTORY".into());
    };
    let trials: usize = trials.parse()?;
    if trials == 0 {
        return Err("positive trial count required".into());
    }
    let dir = Path::new(dir);
    let c = fixtures::fixture(name)?;
    c.kernel.verify()?;
    let compile = || Program::compile(target, &c.kernel, c.launch.block);
    let start = Instant::now();
    let p = compile()?;
    let cold = start.elapsed().as_nanos();
    let contract = p.contract();
    let mut compile_ns = Vec::new();
    for _ in 0..trials {
        let start = Instant::now();
        let other = compile()?;
        compile_ns.push(start.elapsed().as_nanos());
        if p.images() != other.images() || contract != other.contract() {
            return Err("unstable object or launch contract".into());
        }
    }
    let mut cpu = c.input.clone();
    kir::interp::run(&c.kernel, c.launch, &c.params, &mut cpu, &[])?;
    if !c.expected.contains(&cpu) {
        return Err("interpreter disagrees with host".into());
    }
    let mut replay_ns = Vec::new();
    for i in 0..=trials {
        let start = Instant::now();
        if !c.expected.contains(&p.execute(&c)?) {
            return Err("decoded replay disagrees with host".into());
        }
        if i > 0 {
            replay_ns.push(start.elapsed().as_nanos());
        }
    }
    // Change only a scalar binding on an already successful object.
    let negative = if name == "one_word" {
        reject_invalid_range(&p)?;
        r#"{"invalid_read":"rejected"}"#
    } else {
        "{}"
    };
    let unsupported = if name == "vec_add" {
        let source = include_str!("../../../benchmarks/shared/fixtures/smid.kir");
        let probe: Module = source.parse()?;
        probe.verify()?;
        let err = Program::compile(target, &probe.kernels[0], [1; 3])
            .err()
            .ok_or("smid now supported, update capability probe")?;
        let expected = if target == "g13" {
            "unsupported KIR op for G13 lowerer: special SmId"
        } else {
            "unsupported special register"
        };
        if err.to_string() != expected {
            return Err(format!("unexpected smid rejection: {err}").into());
        }
        r#"["special.smid"]"#
    } else {
        "[]"
    };
    let evidence = p.evidence(&c, trials, dir)?;
    fs::write(dir.join("contract"), contract)?;
    fs::write(dir.join("expected"), c.expected.concat())?;
    let (object, desc, decoded) = p.images();
    for (key, image) in [
        ("object", object),
        ("descriptor", desc),
        ("decoded", decoded),
        ("params", &c.params),
        ("input", &c.input),
    ] {
        fs::write(dir.join(key), image)?;
    }
    fs::write(
        dir.join("kir"),
        Module {
            kernels: vec![c.kernel],
        }
        .to_string(),
    )?;
    let allocations: Vec<_> = c.allocations.iter().map(|&(at, size)| [at, size]).collect();
    println!(
        r#"{{{evidence},"unsupported":{unsupported},"negative":{negative},"grid":{:?},"block":{:?},"allocations":{allocations:?},"pointers":{:?},"cold_compile_ns":{cold},"compile_ns":{compile_ns:?},"checked_replay_ns":{replay_ns:?},"static":{}}}"#,
        c.launch.grid,
        c.launch.block,
        c.pointer_offsets,
        p.counters()?
    );
    Ok(())
}

fn reject_invalid_range(p: &Program) -> Result<()> {
    let mut c = fixtures::fixture("one_word")?;
    c.params[24..28].copy_from_slice(&512u32.to_le_bytes());
    let cpu = kir::interp::run(&c.kernel, c.launch, &c.params, &mut c.input.clone(), &[])
        .err()
        .ok_or("interpreter accepted invalid read")?;
    let error = p
        .execute(&c)
        .err()
        .ok_or("decoded program accepted invalid read")?;
    let matches = match p {
        Program::G13(_) => error.to_string().contains("out of bounds"),
        Program::Cdna(_) => error.to_string() == "reusable dispatch trapped",
    };
    if !cpu.to_string().contains("out-of-bounds global load") || !matches {
        return Err(format!("unexpected invalid-read result {cpu}, {error}").into());
    }
    Ok(())
}

// An unsupported direct G13 ordering must not degrade to a relaxed store.
#[test]
fn ordered_alias_observes_publication_or_rejects_explicitly() -> Result<()> {
    let c = fixtures::fixture("ordered_alias")?;
    c.kernel.verify()?;
    let mut cpu = c.input.clone();
    kir::interp::run(&c.kernel, c.launch, &c.params, &mut cpu, &[])?;
    assert!(c.expected.contains(&cpu));
    for target in ["gfx942", "gfx950"] {
        let p = Program::compile(target, &c.kernel, c.launch.block)?;
        assert_eq!(p.execute(&c)?, cpu);
        assert!(matches!(p,Program::Cdna(p) if p.ordered_dispatches()));
    }
    let err = Program::compile("g13", &c.kernel, c.launch.block)
        .err()
        .ok_or("review new G13 direct support")?;
    assert!(err.to_string().contains("order=Release"));
    Ok(())
}
