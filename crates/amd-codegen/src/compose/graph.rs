// SPDX-License-Identifier: MIT OR Apache-2.0
//! Explicit two-view chains. Each observable edge terminates a dispatch.
use super::{Profiles, Workload};
use crate::{AmdArtifact, F32Schedule, simulate_pointwise_f32};
use amd_isa::AmdTarget;
use kir::builder::VerifiedKernel;

pub struct Graph {
    chains: Vec<Vec<AmdArtifact>>,
    block: u32,
    observable: Vec<bool>,
}
impl Graph {
    /// Edges specify which intermediate Y values are observable. The fixed
    /// signature gives every stage the identical X/Y views and domain.
    pub fn compile(
        stages: &[&VerifiedKernel],
        observable: &[bool],
        target: AmdTarget,
        block: u32,
    ) -> Result<Self, String> {
        if !(2..=4).contains(&stages.len()) || observable.len() + 1 != stages.len() {
            return Err("expected two to four stages and one flag per edge".into());
        }
        let emit = |k: &VerifiedKernel, s, reuse| {
            crate::lower::emit_f32(k, target, block, s, reuse).map_err(|e| e.to_string())
        };
        let separate = stages
            .iter()
            .map(|k| emit(k, F32Schedule::Scalar, false))
            .collect::<Result<Vec<_>, _>>()?;
        let mut chains = vec![separate];
        let mut start = 0;
        let mut fused = Vec::new();
        for end in 1..=stages.len() {
            if end == stages.len() || observable[end - 1] {
                fused.push(
                    stages[start]
                        .then_many(&stages[start + 1..end])
                        .map_err(|e| e.to_string())?,
                );
                start = end;
            }
        }
        for schedule in [F32Schedule::Wide, F32Schedule::Packed] {
            let chain = fused
                .iter()
                .map(|k| emit(k, schedule, true))
                .collect::<Result<Vec<_>, _>>()?;
            chains.push(chain);
        }
        Ok(Self {
            chains,
            block,
            observable: observable.to_vec(),
        })
    }
    pub fn chains(&self) -> &[Vec<AmdArtifact>] {
        &self.chains
    }
    pub fn workload(
        &self,
        elements: usize,
        alignment: u32,
        stack: &str,
    ) -> Result<Workload, String> {
        for a in self.chains.iter().flatten() {
            a.contract()
                .grid_for_f32(elements, alignment)
                .map_err(|e| e.to_string())?;
        }
        let chains = self
            .chains
            .iter()
            .map(|c| c.iter().collect())
            .collect::<Vec<_>>();
        Ok(Workload::new(
            stack,
            "dispatch",
            format!("graph-v1/{}/{elements}/{:?}", self.block, self.observable),
            &chains,
        ))
    }
    pub fn select(
        &self,
        elements: usize,
        alignment: u32,
        stack: &str,
        profiles: &Profiles,
    ) -> Result<&[AmdArtifact], String> {
        self.chains[0][0]
            .contract()
            .grid_for_f32(elements, alignment)
            .map_err(|e| e.to_string())?;
        let index = self
            .workload(elements, alignment, stack)
            .map_or(0, |key| profiles.lookup(&key));
        Ok(&self.chains[index])
    }
    /// Return all declared observations in launch order, including final Y.
    pub fn simulate(&self, index: usize, x: &[f32], y: &[f32]) -> Result<Vec<Vec<f32>>, String> {
        let mut outputs = Vec::new();
        let mut current = y.to_vec();
        let chain = self.chains.get(index).ok_or("unknown graph variant")?;
        for (i, a) in chain.iter().enumerate() {
            current = simulate_pointwise_f32(a, x, &current)
                .map_err(|e| e.to_string())?
                .0;
            if index != 0 || self.observable.get(i).copied().unwrap_or(true) {
                outputs.push(current.clone());
            }
        }
        Ok(outputs)
    }
}
