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
    let budget = simulation_budget(launch, binary.code.len());
    simulate_binary(binary, launch.grid, launch.block, &mut mem, budget)
        .map_err(|e| e.to_string())?;
    Ok(mem.device)
}

fn simulation_budget(launch: Launch, code_bytes: usize) -> usize {
    // Large, unrolled tensor kernels can exceed the normal per-thread
    // budget even for one output tile. Only expand it for an explicit
    // above-default interpreter budget and a single bounded threadgroup.
    if launch.grid == [1; 3]
        && launch.block == [256, 1, 1]
        && code_bytes >= 1_000_000
        && launch.step_limit > Launch::default().step_limit
    {
        return launch.step_limit.min(32_000_000) as usize;
    }

    // A 7×7 search over 7×7 patches expands to more than a million
    // instructions per lane after texture sampling is lowered. Allow
    // extra work only on small grids, bounded by 128M total steps.
    let lanes = launch
        .grid
        .into_iter()
        .chain(launch.block)
        .map(u64::from)
        .fold(1_u64, u64::saturating_mul);
    let cap = (128_000_000 / lanes.max(1)).clamp(1_000_000, 2_000_000);
    launch.step_limit.clamp(10_000, cap) as usize
}

#[cfg(test)]
mod tests {
    use super::{Launch, simulation_budget};

    #[test]
    fn large_tile_budget_requires_a_single_cta_and_explicit_limit() {
        let mut launch = Launch {
            block: [256, 1, 1],
            ..Launch::default()
        };
        assert_eq!(simulation_budget(launch, 1_000_000), 1_000_000);
        launch.step_limit = 400_000_000;
        assert_eq!(simulation_budget(launch, 999_999), 1_000_000);
        assert_eq!(simulation_budget(launch, 1_000_000), 32_000_000);
        launch.grid[0] = 2;
        assert_eq!(simulation_budget(launch, 1_000_000), 1_000_000);
    }

    #[test]
    fn simulation_budget_bounds_small_grids_and_preserves_large_launches() {
        let mut launch = Launch {
            block: [8, 8, 1],
            ..Launch::default()
        };
        assert_eq!(simulation_budget(launch, 0), 2_000_000);
        launch.step_limit = 123_456;
        assert_eq!(simulation_budget(launch, 0), 123_456);
        launch.step_limit = u64::MAX;
        launch.grid[2] = 2;
        assert_eq!(simulation_budget(launch, 0), 1_000_000);
        launch.grid = [u32::MAX; 3];
        assert_eq!(simulation_budget(launch, 0), 1_000_000);
    }
}
