//! Shared G13 binding and execution functions used by the CLI and native applications.
use agx_codegen::{
    AgxBinary, LowerConfig, LoweredSiliconKernel, OptLevel, SimMemory, simulate_binary,
};
use agx_iogpu::transport::{rebase_uniform_buffer, validate_uniform_offsets};
use kir::interp::Launch;
use kir::ir::Kernel;

/// Lower structurally verified IR with G13-specific capability and encoding checks.
pub fn compile(kernel: &Kernel, opt_level: OptLevel) -> Result<LoweredSiliconKernel, String> {
    agx_codegen::lower_kir_to_silicon_bundle(
        kernel,
        LowerConfig {
            opt_level,
            ..Default::default()
        },
    )
    .map_err(|e| e.to_string())
}

pub fn uniforms(
    params: &[u8],
    regs: u16,
    ntid_base: u8,
    block: [u32; 3],
) -> Result<Vec<u8>, String> {
    if usize::from(regs) > usize::from(ntid_base) + 3 {
        return Err("kernel requires grid dimensions, use uniforms_for_launch".into());
    }
    pack_dimensions(params, regs, ntid_base, block.into_iter())
}

/// Pack block dimensions followed by optional grid dimensions. Keep the
/// original three-word ABI for kernels that never read nctaid.
pub fn uniforms_for_launch(
    params: &[u8],
    regs: u16,
    ntid_base: u8,
    launch: Launch,
) -> Result<Vec<u8>, String> {
    pack_dimensions(
        params,
        regs,
        ntid_base,
        launch.block.into_iter().chain(launch.grid),
    )
}

fn pack_dimensions(
    params: &[u8],
    regs: u16,
    ntid_base: u8,
    dims: impl Iterator<Item = u32>,
) -> Result<Vec<u8>, String> {
    let len = usize::from(regs) * 4;
    let offset = usize::from(ntid_base) * 4;
    if params.len() > offset || offset + 12 > len {
        return Err("invalid parameter or ntid layout".into());
    }
    let mut out = vec![0; len];
    out[..params.len()].copy_from_slice(params);
    for (slot, dim) in out[offset..].as_chunks_mut::<4>().0.iter_mut().zip(dims) {
        slot.copy_from_slice(&dim.to_le_bytes());
    }
    Ok(out)
}

pub fn simulate(
    binary: &AgxBinary,
    launch: Launch,
    shared_bytes: usize,
    template: &[u8],
    offsets: &[usize],
    device: Vec<u8>,
) -> Result<Vec<u8>, String> {
    const BASE: u64 = 0x15_0000_0000;
    validate_uniform_offsets(template, offsets, device.len()).map_err(|e| e.to_string())?;
    let bytes = rebase_uniform_buffer(template, offsets, BASE).map_err(|e| e.to_string())?;
    let uniforms = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(u32::from_le_bytes)
        .collect();
    let mut mem = SimMemory {
        base_va: BASE,
        device,
        uniforms,
        shared_bytes,
    };
    // A single lane traversing a large by-value argument can execute
    // hundreds of thousands of instructions. Retain a finite per-lane cap.
    let budget = launch.step_limit.clamp(10_000, 1_000_000) as usize;
    simulate_binary(binary, launch.grid, launch.block, &mut mem, budget)
        .map_err(|e| e.to_string())?;
    Ok(mem.device)
}
