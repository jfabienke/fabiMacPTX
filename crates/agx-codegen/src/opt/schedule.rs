// SPDX-License-Identifier: MIT OR Apache-2.0
//! Latency-aware per-block list scheduler on [`VProgram`].
//!
//! Builds a sound dependency DAG (RAW/WAR/WAW + conservative store/barrier ordering) and
//! schedules instructions by ready cycle + critical-path height so:
//! - Independent async `DeviceLoad`s hoist to the top of each block to overlap memory latency.
//! - Independent FP32 `FFma`/`FAdd`/`FMul` chains interleave to hide G13's 4-cycle ALU latency.

use crate::mir::{VBlock, VInst, VProgram, VReg};

/// Scheduling heuristic policy for [`schedule_program_with_policy`].
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum SchedulePolicy {
    /// Ready-cycle + critical-path height (default `-O2`).
    #[default]
    CriticalPath,
    /// Prioritizes instructions that kill/consume live vregs to reduce peak GPR pressure.
    MinRegPressure,
    /// Hoists memory loads and address calculations ahead of ALU work to maximize MLP.
    LoadHoist,
    /// Preserves original block instruction order (no reordering).
    ProgramOrder,
}

impl SchedulePolicy {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::CriticalPath => "crit",
            Self::MinRegPressure => "min_reg",
            Self::LoadHoist => "load_hoist",
            Self::ProgramOrder => "order",
        }
    }
}

/// Statistics reported by [`schedule_program`].
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct ScheduleStats {
    pub blocks_scheduled: usize,
    pub insts_reordered: usize,
}

fn is_load(inst: VInst) -> bool {
    matches!(inst, VInst::DeviceLoad { .. } | VInst::LocalLoad { .. })
}

fn is_store(inst: VInst) -> bool {
    matches!(inst, VInst::DeviceStore { .. } | VInst::LocalStore { .. })
}

fn is_barrier(inst: VInst) -> bool {
    matches!(
        inst,
        VInst::ThreadgroupBarrier | VInst::MemoryBarrier { .. }
    )
}

pub(crate) fn schedule_block(block: &mut VBlock, policy: SchedulePolicy) -> usize {
    let n = block.insts.len();
    if n <= 1 || policy == SchedulePolicy::ProgramOrder {
        return 0;
    }

    let insts = &block.insts;
    let mut defs: Vec<Option<VReg>> = Vec::with_capacity(n);
    let mut uses: Vec<Vec<VReg>> = Vec::with_capacity(n);
    for &inst in insts {
        defs.push(inst.def());
        let mut u = Vec::new();
        inst.uses(&mut u);
        uses.push(u);
    }

    // Build adjacency list `succ[i]` of `(j, latency)` and `in_deg[j]`.
    let mut succ: Vec<Vec<(usize, u32)>> = vec![Vec::new(); n];
    let mut in_deg: Vec<usize> = vec![0; n];

    let mut add_edge = |u: usize, v: usize, lat: u32| {
        if let Some(existing) = succ[u].iter_mut().find(|(dst, _)| *dst == v) {
            if lat > existing.1 {
                existing.1 = lat;
            }
        } else {
            succ[u].push((v, lat));
            in_deg[v] += 1;
        }
    };

    for i in 0..n {
        for j in (i + 1)..n {
            let mut dep_lat: Option<u32> = None;

            // RAW: i defines a vreg that j reads.
            if let Some(d) = defs[i]
                && uses[j].contains(&d)
            {
                dep_lat = Some(dep_lat.map_or(insts[i].latency(), |c| c.max(insts[i].latency())));
            }
            // WAR: i reads a vreg that j redefines.
            if let Some(d) = defs[j]
                && uses[i].contains(&d)
            {
                dep_lat = Some(dep_lat.unwrap_or(0));
            }
            // WAW: i and j define the same vreg.
            if defs[i].is_some() && defs[i] == defs[j] {
                dep_lat = Some(dep_lat.map_or(1, |c| c.max(1)));
            }
            // Barriers serialize all memory ops (and other barriers).
            if (is_barrier(insts[i]) && insts[j].is_memory_or_barrier())
                || (insts[i].is_memory_or_barrier() && is_barrier(insts[j]))
            {
                dep_lat = Some(dep_lat.map_or(1, |c| c.max(1)));
            }
            // Conservative memory alias ordering: stores serialize with any memory op, while
            // independent loads remain free to reorder and overlap!
            if (is_store(insts[i]) && insts[j].is_memory_or_barrier())
                || (insts[i].is_memory_or_barrier() && is_store(insts[j]))
            {
                dep_lat = Some(dep_lat.map_or(1, |c| c.max(1)));
            }

            if let Some(lat) = dep_lat {
                add_edge(i, j, lat);
            }
        }
    }

    // Compute critical-path height from each node to block exit (reverse topological order).
    let mut height = vec![0u32; n];
    for i in (0..n).rev() {
        let mut h = insts[i].latency();
        for &(j, lat) in &succ[i] {
            h = h.max(lat + height[j]);
        }
        height[i] = h;
    }

    // A repeated operand counts once. Only a final use can release its
    // register, so update the local estimate after every scheduling decision.
    let mut remaining = std::collections::BTreeMap::<VReg, usize>::new();
    if policy == SchedulePolicy::MinRegPressure {
        let mut term_uses = Vec::new();
        block.term.uses(&mut term_uses);
        for operands in uses.iter_mut().chain([&mut term_uses]) {
            operands.sort_unstable();
            operands.dedup();
            for &r in operands.iter() {
                *remaining.entry(r).or_default() += 1;
            }
        }
    }
    let priority = |idx: usize, remaining: &std::collections::BTreeMap<VReg, usize>| -> i64 {
        match policy {
            SchedulePolicy::CriticalPath => i64::from(height[idx]),
            SchedulePolicy::MinRegPressure => {
                let released = uses[idx]
                    .iter()
                    .filter(|r| remaining.get(r) == Some(&1))
                    .count() as i64;
                let delta = released - i64::from(defs[idx].is_some());
                (delta << 32) + i64::from(height[idx])
            }
            SchedulePolicy::LoadHoist => {
                let load_bonus: i64 = if is_load(insts[idx]) {
                    1000
                } else if succ[idx].iter().any(|&(v, _)| is_load(insts[v])) {
                    500
                } else {
                    0
                };
                load_bonus + i64::from(height[idx])
            }
            SchedulePolicy::ProgramOrder => -(idx as i64),
        }
    };

    // List schedule: pick ready node with smallest `max(earliest, cur_cycle)` and highest policy
    // priority.
    let mut ready: Vec<usize> = (0..n).filter(|&i| in_deg[i] == 0).collect();
    let mut earliest = vec![0u32; n];
    let mut order = Vec::with_capacity(n);
    let mut cur_cycle = 0u32;

    while !ready.is_empty() {
        let mut best_pos = 0usize;
        for pos in 1..ready.len() {
            let a = ready[best_pos];
            let b = ready[pos];
            let a_wait = earliest[a].saturating_sub(cur_cycle);
            let b_wait = earliest[b].saturating_sub(cur_cycle);
            let pa = priority(a, &remaining);
            let pb = priority(b, &remaining);
            let better = (b_wait < a_wait)
                || (b_wait == a_wait && pb > pa)
                || (b_wait == a_wait && pb == pa && b < a);
            if better {
                best_pos = pos;
            }
        }
        let chosen = ready.swap_remove(best_pos);
        cur_cycle = cur_cycle.max(earliest[chosen]);
        order.push(chosen);
        if policy == SchedulePolicy::MinRegPressure {
            for r in &uses[chosen] {
                if let Some(count) = remaining.get_mut(r) {
                    *count -= 1;
                }
            }
        }
        let issue_cycle = cur_cycle;
        cur_cycle += 1;

        for &(v, lat) in &succ[chosen] {
            earliest[v] = earliest[v].max(issue_cycle + lat);
            in_deg[v] -= 1;
            if in_deg[v] == 0 {
                ready.push(v);
            }
        }
    }

    if order.len() != n {
        return 0;
    }
    let reordered = order
        .iter()
        .enumerate()
        .filter(|&(pos, &orig)| pos != orig)
        .count();
    let new_insts: Vec<VInst> = order.into_iter().map(|i| insts[i]).collect();
    block.insts = new_insts;
    reordered
}

/// Schedules every basic block in `prog` using the specified [`SchedulePolicy`].
pub fn schedule_program_with_policy(prog: &mut VProgram, policy: SchedulePolicy) -> ScheduleStats {
    let mut stats = ScheduleStats::default();
    for block in &mut prog.blocks {
        let moved = schedule_block(block, policy);
        stats.blocks_scheduled += 1;
        stats.insts_reordered += moved;
    }
    stats
}

/// Schedules every basic block in `prog` using [`SchedulePolicy::CriticalPath`].
pub fn schedule_program(prog: &mut VProgram) -> ScheduleStats {
    schedule_program_with_policy(prog, SchedulePolicy::CriticalPath)
}
