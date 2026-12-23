// SPDX-License-Identifier: MIT OR Apache-2.0
use super::{Budget, Candidates, Decision, Inputs, Profiles, Workload};
use crate::{AmdArtifact, general};
use amd_isa::AmdTarget;
use kir::ir::Kernel;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Route {
    General,
    Reusable,
}

enum Control {
    General(general::Program),
    Reusable(general::ReusableProgram),
}

/// Checked dispatch for ordinary flat grids. Programs requiring module images
/// or grid services retain the existing full dispatch API.
pub struct Package {
    control: Control,
    alternatives: Candidates,
}

impl Package {
    pub fn compile(
        kernel: &Kernel,
        target: AmdTarget,
        block: [u32; 3],
        route: Route,
    ) -> Result<Self, String> {
        let control = match route {
            Route::General => Control::General(general::compile(kernel, target, block, true)?),
            Route::Reusable => Control::Reusable(general::compile_reusable(kernel, target, block)?),
        };
        let alternatives = Candidates::build(kernel, target, block, false)?;
        let alternatives = match &control {
            Control::Reusable(g) => alternatives.with_scalarization(kernel, g)?,
            Control::General(g) => alternatives.with_general(kernel, g)?,
        };
        Ok(Self {
            control,
            alternatives,
        })
    }
    pub fn control(&self) -> &AmdArtifact {
        match &self.control {
            Control::General(g) => g.artifact(),
            Control::Reusable(g) => g.artifact(),
        }
    }
    pub fn candidates(&self) -> &Candidates {
        &self.alternatives
    }
    pub fn workload(&self, input: &Inputs<'_>, stack: &str) -> Result<Workload, &'static str> {
        self.alternatives
            .workload(self.control(), input, stack, "resident")
    }
    pub fn bind<'a>(
        &'a self,
        input: Inputs<'a>,
        stack: &str,
        profiles: &Profiles,
    ) -> Result<Dispatch<'a>, String> {
        self.bind_with_budget(input, stack, profiles, None)
    }
    pub fn bind_with_budget<'a>(
        &'a self,
        input: Inputs<'a>,
        stack: &str,
        profiles: &Profiles,
        budget: Option<Budget>,
    ) -> Result<Dispatch<'a>, String> {
        self.validate_control(&input)?;
        let decision = if profiles.is_empty() {
            Decision::incumbent("no_profile")
        } else {
            self.workload(&input, stack)
                .map_or_else(Decision::incumbent, |key| profiles.decide(&key, budget))
        };
        Ok(Dispatch {
            owner: self,
            input,
            decision,
        })
    }

    fn validate_control(&self, input: &Inputs<'_>) -> Result<(), String> {
        if self.alternatives.block != input.launch.block
            || self.alternatives.param_bytes != input.params.len()
            || input.launch.grid.contains(&0)
            || input.launch.grid[0] > self.control().contract().max_grid_x
        {
            return Err("invalid logical launch contract".into());
        }
        if let Control::Reusable(g) = &self.control {
            g.validate_launch(input.launch, input.params, input.arena)?;
            crate::SimMemory::arena_ranges(input.arena.len(), input.ranges)?;
        }
        if let Control::General(g) = &self.control {
            validate_general(g, input)?;
        }
        Ok(())
    }

    /// Resolve immutable objects once. Retain no argument values or buffers.
    /// Drop the prepared decision before updating the profile snapshot.
    pub fn prepare<'a>(
        &'a self,
        input: &Inputs<'_>,
        stack: &'a str,
        profiles: &'a Profiles,
        budget: Option<Budget>,
    ) -> Result<Prepared<'a>, String> {
        self.validate_control(input)?;
        let size = self.alternatives.eligible_size(input);
        let decision = match size {
            Ok(n) if !profiles.is_empty() => profiles.decide(
                &self
                    .alternatives
                    .workload_for_size(self.control(), input, stack, "resident", n),
                budget,
            ),
            Ok(_) => Decision::incumbent("no_profile"),
            Err(reason) => Decision::incumbent(reason),
        };
        Ok(Prepared {
            owner: self,
            _profiles: profiles,
            stack,
            grid: input.launch.grid,
            shared: input.launch.dynamic_shared,
            ranges: input.ranges.to_vec(),
            size,
            decision,
        })
    }
}

/// A decision scoped to the exact package, measurement snapshot and launch class.
pub struct Prepared<'a> {
    owner: &'a Package,
    _profiles: &'a Profiles,
    stack: &'a str,
    grid: [u32; 3],
    shared: usize,
    ranges: Vec<(usize, usize)>,
    size: Result<usize, &'static str>,
    decision: Decision,
}

impl Prepared<'_> {
    pub fn bind<'a>(&'a self, input: Inputs<'a>, stack: &str) -> Result<Dispatch<'a>, String> {
        self.owner.validate_control(&input)?;
        let mut decision = self.decision;
        if decision.choice != 0
            && (stack != self.stack
                || input.launch.grid != self.grid
                || input.launch.dynamic_shared != self.shared
                || input.ranges != self.ranges
                || self.owner.alternatives.eligible_size(&input) != self.size)
        {
            decision = Decision::incumbent("binding_changed");
        }
        Ok(Dispatch {
            owner: self.owner,
            input,
            decision,
        })
    }
}

pub(super) fn validate_general(
    g: &general::Program,
    input: &Inputs<'_>,
) -> Result<(), &'static str> {
    if input.launch.grid[0] == 0
        || input.launch.grid[1..] != [1, 1]
        || input.launch.grid[0] > g.max_grid_x()
    {
        return Err("invalid general grid");
    }
    // Preserve the original pointer ABI even when an alternate
    // schedule could accept offsets within a larger allocation.
    let mut used = Vec::new();
    for a in g
        .artifact()
        .contract()
        .abi
        .args
        .iter()
        .filter(|a| a.is_global_buffer)
    {
        let off = a.offset as usize;
        let start = input
            .params
            .get(off..off + 8)
            .and_then(|b| b.try_into().ok())
            .map(u64::from_le_bytes)
            .and_then(|v| usize::try_from(v).ok())
            .ok_or("pointer argument")?;
        let len = input
            .ranges
            .iter()
            .find(|&&(b, _)| b == start)
            .ok_or("unknown buffer address")?
            .1;
        let end = start.checked_add(len).ok_or("invalid buffer length")?;
        if !start.is_multiple_of(4)
            || len == 0
            || end > input.arena.len()
            || used.iter().any(|&(a, b)| a < end && start < b)
        {
            return Err("expected disjoint aligned buffers");
        }
        used.push((start, end));
    }
    Ok(())
}

pub struct Dispatch<'a> {
    owner: &'a Package,
    input: Inputs<'a>,
    decision: Decision,
}
impl Dispatch<'_> {
    pub fn decision(&self) -> Decision {
        self.decision
    }
    pub fn artifact(&self) -> &AmdArtifact {
        if self.decision.choice == 0 {
            self.owner.control()
        } else {
            &self.owner.alternatives.artifacts()[self.decision.choice - 1]
        }
    }
    pub fn simulate(&self) -> Result<Vec<u8>, String> {
        let i = &self.input;
        if self.decision.choice > 0 {
            return self
                .owner
                .alternatives
                .simulate(self.decision.choice - 1, i);
        }
        let mut bytes = i.arena.to_vec();
        match &self.owner.control {
            Control::General(g) => g.simulate(i.launch.grid, i.params, &mut bytes, i.ranges)?,
            Control::Reusable(g) => g.simulate(i.launch, i.params, &mut bytes, &[], i.ranges)?,
        };
        Ok(bytes)
    }
}

/// Process-local LRU. A compiler revision or feature change creates a new
/// process. Compare the entire verified kernel, including data and policies,
/// without relying on a fingerprint. Never retain a binding or launch result.
pub struct PackageCache {
    capacity: usize,
    entries: std::collections::VecDeque<Cached>,
}

struct Cached {
    kernel: Kernel,
    target: AmdTarget,
    block: [u32; 3],
    route: Route,
    package: std::sync::Arc<Package>,
}

impl PackageCache {
    pub fn new(capacity: usize) -> Self {
        Self {
            capacity,
            entries: Default::default(),
        }
    }
    pub fn compile(
        &mut self,
        k: &Kernel,
        target: AmdTarget,
        block: [u32; 3],
        route: Route,
    ) -> Result<std::sync::Arc<Package>, String> {
        if let Some(i) = self.entries.iter().position(|e| {
            e.target == target && e.block == block && e.route == route && &e.kernel == k
        }) && let Some(entry) = self.entries.remove(i)
        {
            let hit = entry.package.clone();
            self.entries.push_front(entry);
            return Ok(hit);
        }
        let package = std::sync::Arc::new(Package::compile(k, target, block, route)?);
        if self.capacity > 0 {
            if self.entries.len() >= self.capacity {
                self.entries.pop_back();
            }
            self.entries.push_front(Cached {
                kernel: k.clone(),
                target,
                block,
                route,
                package: package.clone(),
            });
        }
        Ok(package)
    }
}
