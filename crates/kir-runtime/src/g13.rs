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
    let len = usize::from(regs) * 4;
    let offset = usize::from(ntid_base) * 4;
    if params.len() > offset || offset + 12 > len {
        return Err("invalid parameter or ntid layout".into());
    }
    let mut out = vec![0; len];
    out[..params.len()].copy_from_slice(params);
    for (slot, dim) in out[offset..].as_chunks_mut::<4>().0.iter_mut().zip(block) {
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
    simulate_binary(binary, launch.grid, launch.block, &mut mem, 10_000)
        .map_err(|e| e.to_string())?;
    Ok(mem.device)
}
