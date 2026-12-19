// SPDX-License-Identifier: MIT OR Apache-2.0
//! Target-independent observations of one verified KIR entry. No target, launch,
//! optimizer or inferred pointer roles are baked into the IR.
use crate::Error;
use crate::builder::VerifiedKernel;
use crate::interp::FloatMode;
use crate::ir::{Kernel, Op, Special, Terminator, Type};
use std::collections::HashMap;

/// Existing KIR warps partition consecutive linear workgroup invocations.
pub const LOGICAL_WARP_SIZE: u32 = 32;

/// Zero-based location within the selected entry.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct Site {
    pub block: usize,
    pub instruction: usize,
}

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct Operand {
    pub ty: Type,
    /// Only a direct SSA constant is proof of a literal. Block arguments
    /// and computed values stay dynamic, even when annotated uniform.
    pub literal: Option<u64>,
}

/// Retain exact KIR attributes (including memory scope, order and FP controls)
/// and typed operands, so a literal collective mask cannot cover a dynamic one.
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub struct Operation<'a> {
    pub op: &'a Op,
    pub inputs: Vec<Operand>,
    pub outputs: Vec<Type>,
}

impl Operation<'_> {
    pub fn observes_subgroup(&self) -> bool {
        self.op.observes_subgroup()
    }
}

impl Op {
    pub(crate) fn observes_subgroup(&self) -> bool {
        matches!(
            self,
            Op::Special(
                Special::LaneId
                    | Special::WarpId
                    | Special::NWarpId
                    | Special::WarpSize
                    | Special::LaneMaskEq
                    | Special::LaneMaskLe
                    | Special::LaneMaskLt
                    | Special::LaneMaskGe
                    | Special::LaneMaskGt
            ) | Op::WarpBarrier
                | Op::Matrix(..)
                | Op::MovMatrix
                | Op::Shuffle(_)
                | Op::Vote(_)
                | Op::ActiveMask
                | Op::Match { .. }
                | Op::Redux { .. }
        )
    }
}

#[derive(Debug, Eq, PartialEq)]
pub struct Requirement<'a> {
    pub operation: Operation<'a>,
    pub sites: Vec<Site>,
}

#[derive(Debug)]
pub struct KernelRequirements<'a> {
    kernel: &'a Kernel,
    mode: FloatMode,
    logical_width: Option<u32>,
    possible_split_barrier: Option<Site>,
    operations: Vec<Requirement<'a>>,
}

impl<'a> KernelRequirements<'a> {
    pub fn kernel(&self) -> &'a Kernel {
        self.kernel
    }

    pub fn mode(&self) -> FloatMode {
        self.mode
    }

    /// None means no known operation observes the logical warp partition.
    pub fn logical_width(&self) -> Option<u32> {
        self.logical_width
    }

    pub fn possible_split_barrier(&self) -> Option<Site> {
        self.possible_split_barrier
    }

    /// Identical requirements are grouped in order of first use.
    pub fn operations(&self) -> &[Requirement<'a>] {
        &self.operations
    }
}

impl Kernel {
    /// Can a branch lead to two different next warp barriers? Propagate
    /// the first site backwards through barrier-free paths, including loops.
    /// Stop at each barrier, so sequential sites after a join stay legal.
    /// Treat branches as potentially varying and masks as possibly overlapping.
    fn possible_split_warp_barrier(&self) -> Option<Site> {
        if !self
            .blocks
            .iter()
            .any(|b| matches!(b.term, Terminator::Cond { .. }))
        {
            return None;
        }
        let first = |block: usize| {
            self.blocks[block]
                .insts
                .iter()
                .position(|i| i.op == Op::WarpBarrier)
                .map(|instruction| Site { block, instruction })
        };
        let mut pending: Vec<_> = (0..self.blocks.len())
            .filter_map(|block| first(block).map(|site| (block, site)))
            .collect();
        if pending.len() < 2 {
            return None;
        }
        let mut preds = vec![Vec::new(); self.blocks.len()];
        let mut barrier = vec![false; self.blocks.len()];
        for &(block, _) in &pending {
            barrier[block] = true;
        }
        for (block, b) in self.blocks.iter().enumerate() {
            for edge in b.term.edges() {
                preds.get_mut(edge.target.0)?.push(block);
            }
        }
        let mut next = vec![None; self.blocks.len()];
        while let Some((block, site)) = pending.pop() {
            for &pred in &preds[block] {
                match next[pred] {
                    Some(other) if other != site => return Some(site),
                    Some(_) => {}
                    None => {
                        next[pred] = Some(site);
                        if !barrier[pred] {
                            pending.push((pred, site));
                        }
                    }
                }
            }
        }
        None
    }

    /// Check mutable/raw IR before interpreting SSA definitions as facts.
    pub fn requirements(&self, mode: FloatMode) -> Result<KernelRequirements<'_>, Error> {
        self.verify()?;
        Ok(infer(self, mode))
    }
}

impl VerifiedKernel {
    /// Reuse structural verification of the immutable builder/import artifact.
    pub fn requirements(&self, mode: FloatMode) -> KernelRequirements<'_> {
        infer(self.kernel(), mode)
    }
}

fn infer(kernel: &Kernel, mode: FloatMode) -> KernelRequirements<'_> {
    // The verifier rejects unreachable blocks. Visit definitions first since
    // dominance does not imply textual order. Sparse SSA IDs are legal.
    let mut defs = HashMap::new();
    for b in &kernel.blocks {
        for d in &b.args {
            defs.insert(
                d.id,
                Operand {
                    ty: d.ty,
                    literal: None,
                },
            );
        }
        for inst in &b.insts {
            let literal = match inst.op {
                Op::Const(x) => Some(x),
                _ => None,
            };
            for d in &inst.results {
                defs.insert(d.id, Operand { ty: d.ty, literal });
            }
        }
    }
    let mut uses = HashMap::<_, Vec<Site>>::new();
    for (block, b) in kernel.blocks.iter().enumerate() {
        for (instruction, inst) in b.insts.iter().enumerate() {
            let operation = Operation {
                op: &inst.op,
                inputs: inst.args.iter().map(|arg| defs[arg]).collect(),
                outputs: inst.results.iter().map(|d| d.ty).collect(),
            };
            uses.entry(operation)
                .or_default()
                .push(Site { block, instruction });
        }
    }
    let mut operations: Vec<_> = uses
        .into_iter()
        .map(|(operation, sites)| Requirement { operation, sites })
        .collect();
    operations.sort_unstable_by_key(|r| r.sites[0]);
    let observes = operations.iter().any(|r| r.operation.observes_subgroup());
    KernelRequirements {
        kernel,
        mode,
        logical_width: observes.then_some(LOGICAL_WARP_SIZE),
        possible_split_barrier: if observes {
            kernel.possible_split_warp_barrier()
        } else {
            None
        },
        operations,
    }
}
