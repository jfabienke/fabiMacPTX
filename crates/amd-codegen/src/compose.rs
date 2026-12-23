// SPDX-License-Identifier: MIT OR Apache-2.0
//! Bounded, case-independent CDNA schedule composition.
mod analysis;
mod reduction;
use amd_isa::AmdTarget;
use kir::ir::{Kernel, Op};
pub use reduction::Reduction;

#[derive(Debug)]
pub struct Analysis {
    pub family: &'static str,
    pub reason: &'static str,
    pub checks: &'static [&'static str],
    map: Option<analysis::Map>,
    sum: Option<kir::builder::SubgroupSum>,
}

pub fn inspect(k: &Kernel, target: AmdTarget, block: [u32; 3]) -> Result<Analysis, String> {
    k.verify().map_err(|e| e.to_string())?;
    target.validate().map_err(|e| e.to_string())?;
    let mut facts = Analysis {
        family: "general",
        reason: "unproven_dataflow",
        checks: &[],
        map: None,
        sum: None,
    };
    if let Some(map) = analysis::pointwise(k) {
        facts.family = if map.alpha.is_some() {
            "saxpy"
        } else {
            "vector_add"
        };
        facts.checks = &[
            "signed_index_range",
            "aligned_16",
            "bounded_spans",
            "output_disjoint_from_other_inputs",
        ];
        facts.reason = if target != AmdTarget::mi350x() {
            "target"
        } else if block[1..] != [1, 1] || !(1..=1024).contains(&block[0]) {
            "geometry"
        } else {
            "matched"
        };
        facts.map = Some(map);
    } else {
        for i in k.blocks.iter().flat_map(|b| &b.insts) {
            match i.op {
                Op::Matrix(..) => {
                    facts.family = "matrix";
                    facts.reason = "unproven_layout_or_accumulation";
                    break;
                }
                Op::Shuffle(..) | Op::Redux { .. } => {
                    facts.family = "subgroup";
                    facts.reason = "unproven_participation";
                }
                _ => {}
            }
        }
    }
    if facts.family == "subgroup"
        && let Some(sum) = reduction::recognize(k, block)
    {
        facts.family = "wrapping_sum";
        facts.reason = if target == AmdTarget::mi350x() {
            "matched"
        } else {
            "target"
        };
        facts.checks = &["full_wave", "disjoint_views"];
        facts.sum = Some(sum);
    }
    Ok(facts)
}

pub(crate) mod map;
use crate::AmdArtifact;
use kir::interp::Launch;

pub struct Candidates {
    analysis: Analysis,
    source: String,
    block: [u32; 3],
    param_bytes: usize,
    programs: Vec<AmdArtifact>,
    scalar: Option<crate::general::ReusableProgram>,
    general: Option<crate::general::Program>,
    module_data: bool,
}

pub struct Inputs<'a> {
    pub launch: Launch,
    pub params: &'a [u8],
    pub ranges: &'a [(usize, usize)],
    pub arena: &'a [u8],
}

fn static_improvement(control: &AmdArtifact, variant: &AmdArtifact) -> bool {
    let old = control.report();
    let new = variant.report();
    new.spill_count <= old.spill_count
        && new.spill_loads <= old.spill_loads
        && new.spill_stores <= old.spill_stores
        && new.lds_bytes <= old.lds_bytes
        && new.wait_count <= old.wait_count
        && new.inst_count <= old.inst_count
        && new.vgpr_count <= old.vgpr_count
        && (new.inst_count < old.inst_count || new.vgpr_count < old.vgpr_count)
}

impl Candidates {
    pub fn build(
        k: &Kernel,
        target: AmdTarget,
        block: [u32; 3],
        inspect_only: bool,
    ) -> Result<Self, String> {
        let analysis = inspect(k, target, block)?;
        let mut programs = Vec::new();
        if !inspect_only
            && analysis.reason == "matched"
            && let Some(map) = analysis.map
        {
            for packed in [false, true] {
                programs.push(map::emit(map, block[0], target, packed)?);
            }
        }
        if !inspect_only
            && analysis.reason == "matched"
            && let Some(sum) = analysis.sum
        {
            let choices = Reduction::compile(sum, target)?;
            programs.extend_from_slice(&choices.variants()[1..]);
        }
        let source = if inspect_only {
            String::new()
        } else {
            format!(
                "{:?}/{:?}",
                k.name,
                k.blocks
                    .iter()
                    .flat_map(|b| &b.insts)
                    .any(|i| matches!(i.op, Op::Shuffle(kir::ir::Shuffle::DownZero)))
            )
        };
        Ok(Self {
            analysis,
            source,
            block,
            param_bytes: k.layout.param,
            programs,
            scalar: None,
            general: None,
            module_data: !k.data.is_empty(),
        })
    }
    /// Keep the original disjoint-array ABI, grid limit and launch checks.
    pub fn with_general(
        mut self,
        k: &Kernel,
        control: &crate::general::Program,
    ) -> Result<Self, String> {
        let art = control.artifact();
        if !self.programs.is_empty()
            || self.source.is_empty()
            || self.module_data
            || !k.data.is_empty()
            || art.target() != AmdTarget::mi350x()
            || !matches!(art.report().schedule, "general" | "parallel")
            || self.block != control.logical_block()
            || control.required_grid().is_some()
        {
            return Ok(self);
        }
        let other = crate::general::compact_general(k, self.block)?;
        if other.artifact().contract() == art.contract()
            && other.artifact().report().schedule == art.report().schedule
            && static_improvement(art, other.artifact())
        {
            self.analysis.family = if art.report().schedule == "parallel" {
                "parallel_operands"
            } else {
                "general_operands"
            };
            self.analysis.reason = "matched";
            self.analysis.checks = &["same_array_abi", "disjoint_views", "same_grid_limit"];
            self.programs.push(other.artifact().clone());
            self.general = Some(other);
        }
        Ok(self)
    }

    pub fn with_scalarization(
        self,
        k: &Kernel,
        control: &crate::general::ReusableProgram,
    ) -> Result<Self, String> {
        if self.module_data || !k.data.is_empty() || control.uses_panel_dispatch() {
            return Ok(self);
        }
        self.with_checked_comparison(k, control)
    }

    /// The full loader can compare programs with module images. Flat
    /// bindings cannot provide the globals or constants for these objects.
    pub fn with_checked_comparison(
        self,
        k: &Kernel,
        control: &crate::general::ReusableProgram,
    ) -> Result<Self, String> {
        use crate::general::OperandPolicy;
        let mut plan = self;
        if plan.programs.is_empty() && control.artifact().target() == AmdTarget::mi350x() {
            // Preserve any accepted bounds schedule. Try independent word
            // arithmetic only when shortening the span test did not help.
            for (policy, family) in [
                (OperandPolicy::Bounds, "checked_operands"),
                (OperandPolicy::Words, "compact_words"),
            ] {
                let variant = crate::general::compile_alternative(k, control, policy)?;
                plan = plan.attach_checked(k, control, variant, family)?;
                if !plan.programs.is_empty() {
                    break;
                }
            }
        }
        Ok(plan)
    }

    /// Compare complete programs including panel jobs with runtime rebasing.
    /// The caller must replay panel programs through the full grid loader.
    pub fn compile_reusable_comparison(
        k: &Kernel,
        target: AmdTarget,
        block: [u32; 3],
    ) -> Result<(crate::general::ReusableProgram, Self), String> {
        let plan = Self::build(k, target, block, false)?;
        if !plan.programs.is_empty() || target != AmdTarget::mi350x() {
            return Ok((crate::general::compile_reusable(k, target, block)?, plan));
        }
        let (control, paired) = crate::general::compile_comparison_control(k, target, block)?;
        let choices = if control.uses_panel_dispatch() {
            plan.attach_checked(k, &control, paired, "compact_panel")?
        } else if control.uses_virtual_clock() {
            plan.attach_checked(k, &control, paired, "clock_operands")?
        } else if control.artifact().report().code_bytes > crate::general::RECOMPILE_LIMIT {
            plan.attach_checked(k, &control, paired, "large_bounds")?
        } else {
            let plan = plan.attach_checked(k, &control, paired, "checked_operands")?;
            if plan.programs.is_empty() {
                let other = crate::general::compile_alternative(
                    k,
                    &control,
                    crate::general::OperandPolicy::Words,
                )?;
                plan.attach_checked(k, &control, other, "compact_words")?
            } else {
                plan
            }
        };
        Ok((control, choices))
    }

    fn attach_checked(
        mut self,
        k: &Kernel,
        control: &crate::general::ReusableProgram,
        variant: Option<crate::general::ReusableProgram>,
        family: &'static str,
    ) -> Result<Self, String> {
        let has_data = !k.data.is_empty();
        if self.module_data != has_data {
            return Err("inconsistent module data contract".into());
        }
        let art = control.artifact();
        if self.programs.is_empty()
            && art.target() == AmdTarget::mi350x()
            && let Some(candidate) = variant
            && candidate.artifact().hsaco_bytes() != art.hsaco_bytes()
            && static_improvement(art, candidate.artifact())
            && (art.report().code_bytes <= crate::general::RECOMPILE_LIMIT
                || candidate.artifact().report().code_bytes <= art.report().code_bytes)
            && self.block == control.logical_block()
            && candidate.same_dispatch_contract(control)
        {
            self.analysis.family = family;
            self.analysis.reason = "matched";
            self.analysis.checks = if control.uses_panel_dispatch() {
                &["same_panel_plan", "affine_staging", "full_loader"]
            } else if control.uses_virtual_clock() {
                &["same_checked_abi", "same_issue_graph", "virtual_ticks"]
            } else if family == "compact_words" {
                &[
                    "same_checked_abi",
                    "integer_identities",
                    "unchanged_memory_order",
                ]
            } else if control.ordered_dispatches() {
                &[
                    "same_checked_abi",
                    "ordered_dispatches",
                    "aligned_global_bounds",
                ]
            } else {
                &[
                    "same_checked_abi",
                    "immutable_dispatch_operands",
                    "aligned_global_bounds",
                ]
            };
            self.programs.push(candidate.artifact().clone());
            self.scalar = Some(candidate);
        }
        Ok(self)
    }
    pub fn id(&self, j: usize) -> &'static str {
        if self.scalar.is_some() || self.general.is_some() {
            self.analysis.family
        } else {
            self.programs
                .get(j)
                .map_or("unknown", |a| a.report().schedule)
        }
    }
    pub fn analysis(&self) -> &Analysis {
        &self.analysis
    }
    /// A reusable alternative can use the incumbent's full module loader.
    /// Fused maps and reductions have separate, restricted binding contracts.
    pub fn checked_program(&self) -> Option<&crate::general::ReusableProgram> {
        self.scalar.as_ref()
    }
    pub fn artifacts(&self) -> &[AmdArtifact] {
        &self.programs
    }
    fn binding(&self, input: &Inputs<'_>) -> Result<map::Bound, &'static str> {
        if self.block != input.launch.block || self.param_bytes != input.params.len() {
            return Err("contract");
        }
        let map = self.analysis.map.ok_or("unproven_dataflow")?;
        map.bind(
            input.launch.grid,
            self.block[0],
            input.params,
            input.ranges,
            input.arena.len(),
        )
    }
    pub fn eligible(&self, input: &Inputs<'_>) -> Result<(), &'static str> {
        self.eligible_size(input).map(|_| ())
    }
    // Shared by full measurement-key construction and warm rebinding.
    fn eligible_size(&self, input: &Inputs<'_>) -> Result<usize, &'static str> {
        if self.module_data
            || self
                .scalar
                .as_ref()
                .is_some_and(|p| p.uses_panel_dispatch() || p.uses_virtual_clock())
        {
            return Err("external_bindings");
        }
        if self.programs.is_empty() {
            return Err("no_candidates");
        }
        if input.launch.block != self.block || input.params.len() != self.param_bytes {
            return Err("contract");
        }
        if let Some(program) = &self.scalar {
            return program
                .validate_launch(input.launch, input.params, input.arena)
                .map(|_| input.arena.len())
                .map_err(|_| "contract");
        }
        if input.launch.dynamic_shared != 0 {
            return Err("dynamic_shared");
        }
        if let Some(program) = &self.general {
            return package::validate_general(program, input).map(|_| input.arena.len());
        }
        if self.analysis.sum.is_some() {
            return reduction::spans(input).map(|_| input.arena.len());
        }
        self.binding(input).map(|bound| bound.bytes / 4)
    }
    pub fn simulate(&self, index: usize, input: &Inputs<'_>) -> Result<Vec<u8>, String> {
        let artifact = self.programs.get(index).ok_or("unknown candidate")?;
        self.eligible(input)?;
        if self.scalar.is_none() && self.general.is_none() && self.analysis.sum.is_some() {
            return reduction::simulate(artifact, input);
        }
        let mut arena = input.arena.to_vec();
        if let Some(p) = &self.scalar {
            p.simulate(input.launch, input.params, &mut arena, &[], input.ranges)?;
            return Ok(arena);
        }
        if let Some(g) = &self.general {
            g.simulate(input.launch.grid, input.params, &mut arena, input.ranges)?;
            return Ok(arena);
        }
        let bound = self.binding(input)?;
        bound.simulate(artifact, input.launch.grid[0], &mut arena)?;
        Ok(arena)
    }
}

mod profile;
pub use profile::{Budget, Decision, Profiles, Sweep, Workload};
impl Candidates {
    pub fn workload(
        &self,
        control: &AmdArtifact,
        input: &Inputs<'_>,
        stack: &str,
        objective: &str,
    ) -> Result<Workload, &'static str> {
        let n = self.eligible_size(input)?;
        Ok(self.workload_for_size(control, input, stack, objective, n))
    }

    fn workload_for_size(
        &self,
        control: &AmdArtifact,
        input: &Inputs<'_>,
        stack: &str,
        objective: &str,
        n: usize,
    ) -> Workload {
        let mut programs = vec![vec![control]];
        programs.extend(self.programs.iter().map(|a| vec![a]));
        Workload::new(
            stack,
            objective,
            format!(
                "amd-v2/{}/{}/{}/{:?}/{:?}/{}/{n}/{:?}/{:?}",
                self.source,
                self.analysis.family,
                control.report().schedule,
                self.block,
                input.launch.grid,
                input.launch.dynamic_shared,
                self.analysis.map,
                input.ranges
            ),
            &programs,
        )
    }
}

mod package;
pub use package::{Dispatch, Package, PackageCache, Prepared, Route};
mod graph;
pub use graph::Graph;
mod matrix;
pub use matrix::{Layout, Matrices, PackedInput};
