// SPDX-License-Identifier: MIT OR Apache-2.0
//! Counted natural-loop unrolling pass on [`VProgram`].
//!
//! Recognizes single-block counted loops (`b -> b` via `VTerm::BranchGe { a: iv, b: bound, yes:
//! exit, no: b }`) whose induction variable `iv` is incremented by a constant `step` and whose
//! `(init, bound)` are known constants in the predecessor block:
//! - If total trip count `trips <= max_factor`: **full unroll** (eliminates the loop branch).
//! - If `trips % factor == 0`: **partial unroll by `factor`** (reduces branch/compare overhead by
//!   `factor`x while exposing `factor`x more ILP to the peephole and scheduler passes).

use std::collections::BTreeMap;

use crate::mir::{VInst, VProgram, VReg, VSrc, VTerm};

/// Statistics reported by [`unroll_loops`].
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct UnrollStats {
    pub loops_fully_unrolled: usize,
    pub loops_partially_unrolled: usize,
}

/// Unrolls counted natural loops in `prog` up to `factor` (e.g., `4` or `8`).
pub fn unroll_loops(prog: &mut VProgram, factor: usize) -> UnrollStats {
    let mut stats = UnrollStats::default();
    if factor <= 1 || prog.blocks.is_empty() {
        return stats;
    }

    // Collect known constant initializations from block 0 (entry/preheader).
    let mut entry_consts: BTreeMap<VReg, u32> = BTreeMap::new();
    for &inst in &prog.blocks[0].insts {
        match inst {
            VInst::MovImm32 { dst, imm } => {
                entry_consts.insert(dst, imm);
            }
            VInst::Mov {
                dst,
                src: VSrc::Imm16(v),
            } => {
                entry_consts.insert(dst, u32::from(v));
            }
            _ => {
                if let Some(d) = inst.def() {
                    entry_consts.remove(&d);
                }
            }
        }
    }

    for bi in 0..prog.blocks.len() {
        let VTerm::BranchGe {
            a: iv,
            b: bound,
            yes: exit,
            no: latch,
        } = prog.blocks[bi].term
        else {
            continue;
        };
        if latch != bi || exit == bi {
            continue;
        }

        // Verify `bound` is loop-invariant and `iv` is stepped by a constant at the latch.
        let mut bound_modified = false;
        let mut iv_step: Option<(usize, u16)> = None;
        for (idx, &inst) in prog.blocks[bi].insts.iter().enumerate() {
            if inst.def() == Some(bound) {
                bound_modified = true;
            }
            if let VInst::IAdd {
                dst,
                a: VSrc::Reg(src),
                b: VSrc::Imm16(step),
            } = inst
                && dst == iv
                && src == iv
                && step > 0
            {
                iv_step = Some((idx, step));
            }
        }
        if bound_modified {
            continue;
        }
        let Some((_step_idx, step)) = iv_step else {
            continue;
        };

        // Check if `(init, limit)` are known constants from the preheader.
        let (Some(&init), Some(&limit)) = (entry_consts.get(&iv), entry_consts.get(&bound)) else {
            continue;
        };
        if limit <= init {
            continue;
        }
        let diff = limit - init;
        let step_u32 = u32::from(step);
        if !diff.is_multiple_of(step_u32) {
            continue;
        }
        let trips = (diff / step_u32) as usize;
        if trips <= 1 {
            continue;
        }

        let body = prog.blocks[bi].insts.clone();
        if trips <= factor {
            // Full unroll: clone body `trips` times and replace back-edge with unconditional jump.
            let mut unrolled = Vec::with_capacity(body.len() * trips);
            for _ in 0..trips {
                unrolled.extend_from_slice(&body);
            }
            prog.blocks[bi].insts = unrolled;
            prog.blocks[bi].term = VTerm::Jump(exit);
            stats.loops_fully_unrolled += 1;
        } else if trips.is_multiple_of(factor) {
            // Partial unroll by `factor`: clone body `factor` times, keep the `BranchGe` latch.
            let mut unrolled = Vec::with_capacity(body.len() * factor);
            for _ in 0..factor {
                unrolled.extend_from_slice(&body);
            }
            prog.blocks[bi].insts = unrolled;
            stats.loops_partially_unrolled += 1;
        }
    }

    stats
}
