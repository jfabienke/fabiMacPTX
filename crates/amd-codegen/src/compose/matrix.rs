// SPDX-License-Identifier: MIT OR Apache-2.0
//! Bounded K32 panels for an explicit, grouped-reduction matrix contract.
use super::{Profiles, Workload};
use crate::{MatrixProgram, MatrixSchedule, PanelTransfer, compile_matrix, simulate_matrix};
use amd_isa::AmdTarget;
use kir::builder::{MatrixInput, MatrixPlan};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Layout {
    RowMajor,
    K8,
}

/// Keep the element type and layout attached to the bytes even when two
/// layouts use precisely the same allocation size.
pub struct PackedInput {
    layout: Layout,
    plan: MatrixPlan,
    bytes: Vec<u8>,
}
impl PackedInput {
    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }
}

pub struct Matrices {
    layout: Layout,
    plan: MatrixPlan,
    variants: Vec<MatrixProgram>,
}
impl Matrices {
    /// Layout is caller-owned. Never infer a different accumulation contract
    /// or silently convert a pair of views into a packed allocation.
    pub fn compile(plan: MatrixPlan, layout: Layout, target: AmdTarget) -> Result<Self, String> {
        if target != AmdTarget::mi350x()
            || !matches!(plan.input, MatrixInput::F16 | MatrixInput::Bf16)
            || plan.n < 128
        {
            return Err("K32 composition requires gfx950, FP16/BF16 and N >= 128".into());
        }
        let row_major = layout == Layout::RowMajor;
        let pipeline = PanelTransfer::Pipelined { row_major };
        let control = if row_major {
            PanelTransfer::RowMajor
        } else {
            PanelTransfer::Cooperative
        };
        let large = if row_major {
            PanelTransfer::GroupedXor
        } else {
            pipeline
        };
        let mut variants = Vec::new();
        for (tiles, transfer) in [(2, control), (2, pipeline), (4, large)] {
            let program = compile_matrix(
                plan,
                target,
                256,
                MatrixSchedule::PanelK32 { tiles, transfer },
            )
            .map_err(|e| e.to_string())?;
            if program.artifact().report().spill_count != 0 {
                return Err("unexpected matrix spill".into());
            }
            variants.push(program);
        }
        Ok(Self {
            plan,
            layout,
            variants,
        })
    }
    pub fn variants(&self) -> &[MatrixProgram] {
        &self.variants
    }
    pub fn pack(&self, a: &[u16], b: &[u16]) -> Result<PackedInput, String> {
        let data = self.variants[0]
            .pack_inputs(a, b)
            .map_err(|e| e.to_string())?;
        let bytes = data.into_iter().flat_map(u16::to_le_bytes).collect();
        Ok(PackedInput {
            plan: self.plan,
            layout: self.layout,
            bytes,
        })
    }
    pub fn workload(&self, stack: &str) -> Workload {
        let programs = self
            .variants
            .iter()
            .map(|p| vec![p.artifact()])
            .collect::<Vec<_>>();
        Workload::new(
            stack,
            "resident",
            format!("k32-v1/{:?}/{:?}", self.plan, self.layout),
            &programs,
        )
    }
    fn check(&self, input: &PackedInput) -> Result<(), String> {
        if input.plan != self.plan || input.layout != self.layout {
            return Err("layout_mismatch".into());
        }
        Ok(())
    }
    /// Input/output are separate allocations. The returned program fixes
    /// both physical dimensions and must travel with the original input.
    pub fn select(
        &self,
        input: &PackedInput,
        alignment: u32,
        output_bytes: usize,
        stack: &str,
        profiles: &Profiles,
    ) -> Result<(&MatrixProgram, u32), String> {
        self.check(input)?;
        if alignment < 16 || !alignment.is_power_of_two() {
            return Err("input_alignment".into());
        }
        let p = &self.variants[profiles.lookup(&self.workload(stack))];
        let grid = p
            .grid(input.bytes.len(), output_bytes)
            .map_err(|e| e.to_string())?;
        Ok((p, grid))
    }
    pub fn simulate(&self, index: usize, input: &PackedInput) -> Result<Vec<u8>, String> {
        self.check(input)?;
        let p = self.variants.get(index).ok_or("unknown matrix variant")?;
        simulate_matrix(p, &input.bytes)
            .map(|r| r.0)
            .map_err(|e| e.to_string())
    }
}
