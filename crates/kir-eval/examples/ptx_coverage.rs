//! Offline entry-level coverage for benchmarks/cuda. Never submit corpus kernels.
use agx_codegen::{LowerConfig, OptLevel, lower_isolated_to_silicon_bundle};
use kir::ir::Op;
use kir::ptx::{lower_entry, text_entries};
use kir_eval::json::escape;
use std::fs;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dir = std::env::args_os().nth(1).ok_or("expected PTX directory")?;
    let mut files = fs::read_dir(dir)?
        .map(|p| p.map(|e| e.path()))
        .collect::<Result<Vec<_>, _>>()?;
    files.retain(|p| p.extension().is_some_and(|s| s == "ptx"));
    files.sort();
    if files.is_empty() {
        return Err("no PTX modules".into());
    }
    let config = LowerConfig {
        opt_level: OptLevel::O2 { unroll_factor: 4 },
        ..Default::default()
    };
    for file in files {
        let src = fs::read_to_string(&file)?;
        let name = file
            .file_name()
            .and_then(|n| n.to_str())
            .ok_or("invalid filename")?;
        let entries = text_entries(&src).map_err(|e| format!("{name}: {e}"))?;
        for text in entries {
            let record = |stage: &str, opaque: bool, error: &str| {
                println!(
                    r#"{{"file":{},"entry":{},"stage":"{stage}","opaque":{opaque},"error":{}}}"#,
                    escape(name),
                    escape(text.name),
                    escape(error)
                );
            };
            let entry = match text.parse() {
                Ok(e) => e,
                Err(e) => {
                    record("parse", false, &e.to_string());
                    continue;
                }
            };
            let kernel = match lower_entry(&entry) {
                Ok(k) => k,
                Err(e) => {
                    record("lower", false, &e.to_string());
                    continue;
                }
            };
            let opaque = kernel
                .blocks
                .iter()
                .flat_map(|b| &b.insts)
                .any(|i| matches!(i.op, Op::Opaque { .. } | Op::OpaqueTexture(_)));
            match lower_isolated_to_silicon_bundle(&kernel, config) {
                Ok(bundle) => {
                    let binary = &bundle.silicon;
                    let result = preflight(&kernel, &bundle);
                    let error = result.as_ref().err().map_or("", String::as_str);
                    println!(
                        r#"{{"file":{},"entry":{},"stage":"g13","opaque":{opaque},"error":"","bytes":{},"slot_ok":{},"slot_error":{},"arena":{},"scratch_stride":{},"cta_stride":{},"trap":{}}}"#,
                        escape(name),
                        escape(text.name),
                        binary.code.len(),
                        result.is_ok(),
                        escape(error),
                        binary.requires_module_arena,
                        binary.scratch_stride,
                        binary.cta_stride,
                        binary.contains_trap
                    );
                }
                Err(e) => record("codegen", opaque, &e.to_string()),
            }
        }
    }
    Ok(())
}

// Use the same slot and submission verifiers as Direct IOGPU, with synthetic
// addresses. This checks binary eligibility only. No driver is opened.
fn preflight(
    kernel: &kir::ir::Kernel,
    bundle: &agx_codegen::LoweredSiliconKernel,
) -> Result<(), String> {
    use agx_iogpu::transport::{LiveKernelInput, ModuleArena};
    let binary = &bundle.silicon;
    let launch = kir_eval::Launch {
        block: [32, 1, 1],
        ..Default::default()
    };
    let arena = if binary.requires_module_arena {
        let mem = kir::interp::static_memory(&kir::ir::Module {
            kernels: vec![kernel.clone()],
        })
        .map_err(|e| e.to_string())?;
        Some(
            ModuleArena::pack(
                mem.global,
                &mem.constant,
                &[0; 16],
                vec![0; kernel.layout.param],
                binary.scratch_stride != 0 || agx_codegen::dispatch_indirect_params(kernel),
            )
            .with_scratch(
                binary.scratch_stride,
                binary.cta_stride,
                launch.grid,
                launch.block,
            )?,
        )
    } else {
        None
    };
    let (params, relocs) = arena.as_ref().map(ModuleArena::fields).unwrap_or_default();
    let uniform_template = kir_runtime::g13::uniforms_for_launch(
        params,
        bundle.tier1.uniform_regs,
        bundle.tier1.ntid_uniform_base,
        launch,
    )?;
    let global_bytes = arena.as_ref().map_or(16, |a| a.image().len()) as u64;
    let input = LiveKernelInput {
        id: kernel.name.clone(),
        binary: binary.clone(),
        grid: launch.grid,
        block: launch.block,
        uniform_template,
        rebase_offsets: relocs.to_vec(),
        module_arena: arena,
    };
    use agx_iogpu::wire::{G13_STATE_BYTES, G13StateLayout};
    use agx_iogpu::{
        BuiltSegmentList, ComputeHardwareKernelCommand, HardwareKernelCommandHeader, MemoryRange,
        POOL1_USC_EXEC_BASE, POOL5_DATA_BASE, RESOURCE_FLAG_COMPUTE_RO, RESOURCE_FLAG_COMPUTE_RW,
        ResourceBinding, SILICON_CDM_ACTIVE_BYTES, verify_silicon_binary_submission,
    };
    let heap =
        agx_iogpu::transport::ShaderHeap::plan([binary.code.len()]).map_err(|e| e.to_string())?;
    heap.check_base(0).map_err(|e| e.to_string())?;
    let code_bytes = u64::from(heap.bytes);
    let global = POOL5_DATA_BASE;
    let allocation = (global_bytes + 16).next_multiple_of(0x4000);
    let uniform = global + allocation;
    let cdm = uniform + 0x4000;
    let aux = cdm + 0x4000;
    let pipe = 0x1000_0000u32;
    let regions = [
        (global, allocation, true, false),
        (uniform, 0x4000, false, false),
        (cdm, 0x4000, false, false),
        (aux, G13_STATE_BYTES, true, false),
        (POOL1_USC_EXEC_BASE, code_bytes, false, true),
        (POOL1_USC_EXEC_BASE + u64::from(pipe), 0x4000, false, false),
    ];
    let mut bindings = Vec::new();
    let mut owned = Vec::new();
    for (i, (gpu_va, size, write, is_code_heap)) in regions.into_iter().enumerate() {
        let res_id = i as u32 + 1;
        bindings.push(ResourceBinding {
            res_id,
            flags: if write {
                RESOURCE_FLAG_COMPUTE_RW
            } else {
                RESOURCE_FLAG_COMPUTE_RO
            },
        });
        owned.push(MemoryRange {
            res_id,
            gpu_va,
            size,
            is_code_heap,
        });
    }
    let seg = BuiltSegmentList::build(0x100_0002, 0, 0x338, 0x4000, &bindings)
        .map_err(|e| e.to_string())?;
    let cmd = ComputeHardwareKernelCommand {
        cdm_stream_start_va: cdm,
        cdm_stream_end_va: cdm + SILICON_CDM_ACTIVE_BYTES as u64,
        ..Default::default()
    }
    .with_state(G13StateLayout::M1Ultra, aux)
    .ok_or("state layout overflow")?;
    let (patched, stream) = input
        .prepare_slot(uniform, 0, pipe)
        .map_err(|e| e.to_string())?;
    verify_silicon_binary_submission(
        &HardwareKernelCommandHeader::default(),
        &cmd,
        &seg,
        &owned,
        &patched,
        &stream,
        POOL1_USC_EXEC_BASE,
        global,
    )
    .map_err(|e| e.to_string())
}
