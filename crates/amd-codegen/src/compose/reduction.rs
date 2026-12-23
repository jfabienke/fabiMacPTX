// SPDX-License-Identifier: MIT OR Apache-2.0
use super::{Inputs, Profiles, Workload};
use crate::{AmdArtifact, SumSchedule, compile_sum, simulate_two_buffer_u32};
use amd_isa::AmdTarget;
use kir::{
    builder::{SubgroupSum, SubgroupWidth},
    ir::Kernel,
};

// Exact SSA equality includes masks, barrier, block-local addressing and
// every output. Never infer a broadcast sum from the presence of a shuffle.
pub(super) fn recognize(k: &Kernel, block: [u32; 3]) -> Option<SubgroupSum> {
    if block[1..] != [1, 1] || !k.data.is_empty() || k.params.len() != 2 {
        return None;
    }
    for width in [SubgroupWidth::Logical32, SubgroupWidth::Native] {
        let plan = SubgroupSum::plan(width, 64, block[0]).ok()?;
        let verified = plan.expand().ok()?;
        let expected = verified.kernel();
        if k.layout == expected.layout
            && k.blocks == expected.blocks
            && k.params
                .iter()
                .zip(&expected.params)
                .all(|(a, b)| (a.offset, a.size, a.ty) == (b.offset, b.size, b.ty))
        {
            return Some(plan);
        }
    }
    None
}

pub struct Reduction {
    variants: Vec<AmdArtifact>,
    plan: SubgroupSum,
}
impl Reduction {
    pub fn compile(plan: SubgroupSum, target: AmdTarget) -> Result<Self, String> {
        let mut variants = Vec::new();
        for schedule in [
            SumSchedule::Butterfly,
            SumSchedule::Dpp,
            SumSchedule::Register,
        ] {
            if schedule != SumSchedule::Butterfly && target != AmdTarget::mi350x() {
                break;
            }
            variants.push(compile_sum(plan, schedule, target).map_err(|e| e.to_string())?);
        }
        Ok(Self { variants, plan })
    }
    pub fn variants(&self) -> &[AmdArtifact] {
        &self.variants
    }
    pub fn workload(&self, n: usize, stack: &str) -> Result<Workload, String> {
        let mut programs = Vec::new();
        for a in &self.variants {
            a.contract().grid_for_u32(n, 4).map_err(|e| e.to_string())?;
            programs.push(vec![a]);
        }
        Ok(Workload::new(
            stack,
            "dispatch",
            format!("sum-v1/{}/{}/{n}", self.plan.width(), self.plan.block_x()),
            &programs,
        ))
    }
    pub fn select(
        &self,
        n: usize,
        stack: &str,
        profiles: &Profiles,
    ) -> Result<&AmdArtifact, String> {
        let key = self.workload(n, stack)?;
        Ok(&self.variants[profiles.lookup(&key)])
    }
}

pub(super) fn spans(input: &Inputs<'_>) -> Result<(usize, usize, usize), &'static str> {
    let launch = input.launch;
    if launch.grid[1..] != [1, 1] || launch.grid[0] == 0 {
        return Err("geometry");
    }
    let bytes = launch.grid[0]
        .checked_mul(launch.block[0])
        .and_then(|n| n.checked_mul(4))
        .filter(|n| *n <= i32::MAX as u32)
        .ok_or("span")? as usize;
    let offset = |p: usize| {
        let raw = input
            .params
            .get(p..p + 8)
            .and_then(|v| v.try_into().ok())
            .map(u64::from_le_bytes)
            .ok_or("parameter_size")?;
        let off = usize::try_from(raw).map_err(|_| "span")?;
        let end = off.checked_add(bytes).ok_or("span")?;
        if off % 4 != 0
            || end > input.arena.len()
            || !input.ranges.iter().any(|&(b, n)| {
                b <= off
                    && b.checked_add(n)
                        .is_some_and(|e| end <= e && e <= input.arena.len())
            })
        {
            return Err("span");
        }
        Ok(off)
    };
    let (a, b) = (offset(0)?, offset(8)?);
    if a.abs_diff(b) < bytes {
        return Err("alias");
    }
    Ok((a, b, bytes))
}

pub(super) fn simulate(art: &AmdArtifact, input: &Inputs<'_>) -> Result<Vec<u8>, String> {
    let (a, b, n) = spans(input)?;
    let mut result = input.arena.to_vec();
    let x = input.arena[a..a + n]
        .as_chunks::<4>()
        .0
        .iter()
        .map(|w| u32::from_le_bytes(*w))
        .collect::<Vec<_>>();
    let (y, _) = simulate_two_buffer_u32(art, input.launch.grid[0], &x, x.len())
        .map_err(|e| e.to_string())?;
    for (dst, word) in result[b..b + n].as_chunks_mut::<4>().0.iter_mut().zip(y) {
        *dst = word.to_le_bytes();
    }
    Ok(result)
}
