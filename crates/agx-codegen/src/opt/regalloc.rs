// SPDX-License-Identifier: MIT OR Apache-2.0
//! Chaitin-Briggs graph-coloring register allocator with move coalescing and automatic minimal
//! scoreboard/wait emission (`VProgram -> Vec<AgxInst>`).

use std::collections::{BTreeMap, BTreeSet};

use crate::isa::{AgxInst, BaseAddr, MAX_GPR, Reg, Src};
use crate::mir::{VBase, VInst, VProgram, VReg, VSrc, VTerm};

/// Scoreboard slot assignment policy for async device memory operations.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum ScoreboardPolicy {
    /// Round-robin across 8 logical scoreboard slots (`0..=7`, default `-O2`).
    #[default]
    RoundRobin,
    /// Batch consecutive independent loads onto slot `0` so a single `wait 0` retires all
    /// outstanding loads at once (reduces code size and wait overhead on G13).
    BatchSlotZero,
    /// Alternate across Apple G13's 2 hardware scoreboard slots (`0` and `1`), waiting only on
    /// register hazards.
    DualSlot,
}

impl ScoreboardPolicy {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::RoundRobin => "rr8",
            Self::BatchSlotZero => "batch0",
            Self::DualSlot => "dual2",
        }
    }
}

/// Statistics reported by [`allocate_and_emit`].
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct RegAllocStats {
    pub vregs_allocated: usize,
    pub physical_gprs_used: u8,
    pub moves_coalesced: usize,
}

/// Errors from graph-coloring register allocation.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum RegAllocError {
    /// Register pressure exceeded G13's 128 physical 32-bit GPRs.
    SpillRequired { vreg: VReg },
}

impl std::fmt::Display for RegAllocError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::SpillRequired { vreg } => {
                write!(
                    f,
                    "vreg {:?} could not be colored within 128 G13 GPRs",
                    vreg
                )
            }
        }
    }
}

impl std::error::Error for RegAllocError {}

/// Computes per-block `(live_in, live_out)` sets via backward dataflow fixed-point.
fn compute_liveness(prog: &VProgram) -> (Vec<BTreeSet<VReg>>, Vec<BTreeSet<VReg>>) {
    let nb = prog.blocks.len();
    let mut use_sets: Vec<BTreeSet<VReg>> = vec![BTreeSet::new(); nb];
    let mut def_sets: Vec<BTreeSet<VReg>> = vec![BTreeSet::new(); nb];
    let mut tmp = Vec::new();

    for (bi, block) in prog.blocks.iter().enumerate() {
        for &inst in &block.insts {
            tmp.clear();
            inst.uses(&mut tmp);
            for &u in &tmp {
                if !def_sets[bi].contains(&u) {
                    use_sets[bi].insert(u);
                }
            }
            if let Some(d) = inst.def() {
                def_sets[bi].insert(d);
            }
        }
        tmp.clear();
        block.term.uses(&mut tmp);
        for &u in &tmp {
            if !def_sets[bi].contains(&u) {
                use_sets[bi].insert(u);
            }
        }
    }

    let mut live_in: Vec<BTreeSet<VReg>> = vec![BTreeSet::new(); nb];
    let mut live_out: Vec<BTreeSet<VReg>> = vec![BTreeSet::new(); nb];
    let mut succs = Vec::new();

    loop {
        let mut changed = false;
        for bi in (0..nb).rev() {
            succs.clear();
            prog.blocks[bi].term.successors(&mut succs);
            let mut new_out = BTreeSet::new();
            for &s in &succs {
                if let Some(si) = live_in.get(s) {
                    new_out.extend(si.iter().copied());
                }
            }
            let mut new_in = use_sets[bi].clone();
            for &v in &new_out {
                if !def_sets[bi].contains(&v) {
                    new_in.insert(v);
                }
            }
            if new_out != live_out[bi] || new_in != live_in[bi] {
                live_out[bi] = new_out;
                live_in[bi] = new_in;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    (live_in, live_out)
}

/// Runs Chaitin-Briggs graph coloring (`K = 128`) with move-preference coalescing.
/// Colors virtual registers using Chaitin-Briggs graph coloring with optional move coalescing.
///
/// # Errors
/// Returns [`RegAllocError`] if register pressure exceeds G13's 128 physical GPRs.
pub fn color_vregs_with_options(
    prog: &VProgram,
    coalesce_moves: bool,
) -> Result<(BTreeMap<VReg, u8>, RegAllocStats), RegAllocError> {
    let (_live_in, live_out) = compute_liveness(prog);

    let mut adj: BTreeMap<VReg, BTreeSet<VReg>> = BTreeMap::new();
    let mut move_partners: BTreeMap<VReg, Vec<VReg>> = BTreeMap::new();
    let mut tmp = Vec::new();

    let ensure_node = |adj: &mut BTreeMap<VReg, BTreeSet<VReg>>, v: VReg| {
        adj.entry(v).or_default();
    };

    for (bi, block) in prog.blocks.iter().enumerate() {
        let mut live = live_out[bi].clone();
        for &v in &live {
            ensure_node(&mut adj, v);
        }
        tmp.clear();
        block.term.uses(&mut tmp);
        for &u in &tmp {
            ensure_node(&mut adj, u);
            live.insert(u);
        }

        for &inst in block.insts.iter().rev() {
            let mov_src = match inst {
                VInst::Mov {
                    dst,
                    src: VSrc::Reg(s),
                } if dst != s => {
                    move_partners.entry(dst).or_default().push(s);
                    move_partners.entry(s).or_default().push(dst);
                    Some(s)
                }
                _ => None,
            };

            if let Some(d) = inst.def() {
                ensure_node(&mut adj, d);
                for &l in &live {
                    if l != d && mov_src != Some(l) {
                        adj.entry(d).or_default().insert(l);
                        adj.entry(l).or_default().insert(d);
                    }
                }
                live.remove(&d);
            }
            tmp.clear();
            inst.uses(&mut tmp);
            for &u in &tmp {
                ensure_node(&mut adj, u);
                live.insert(u);
            }
        }
    }

    // Chaitin-Briggs simplify phase.
    let k = usize::from(MAX_GPR) + 1;
    // When every vertex starts below K, removals can only decrease degree.
    // The usual first-eligible rule then picks exactly the sorted key order.
    let mut stack: Vec<VReg> =
        if adj.len() <= k || adj.values().all(|neighbors| neighbors.len() < k) {
            adj.keys().copied().collect()
        } else {
            let mut remaining: BTreeSet<VReg> = adj.keys().copied().collect();
            let mut stack: Vec<VReg> = Vec::with_capacity(remaining.len());

            while !remaining.is_empty() {
                let low_deg = remaining
                    .iter()
                    .copied()
                    .find(|v| adj[v].iter().filter(|n| remaining.contains(n)).count() < k);
                let pick = match low_deg {
                    Some(v) => v,
                    None => remaining
                        .iter()
                        .copied()
                        .min_by_key(|v| adj[v].iter().filter(|n| remaining.contains(n)).count())
                        .unwrap_or(VReg(0)),
                };
                remaining.remove(&pick);
                stack.push(pick);
            }

            stack
        };

    // Select phase with move-coalescing preference.
    let mut colors: BTreeMap<VReg, u8> = BTreeMap::new();
    let mut max_color = 0u8;

    while let Some(v) = stack.pop() {
        let mut forbidden = [false; 128];
        for &nb in &adj[&v] {
            if let Some(&c) = colors.get(&nb) {
                forbidden[usize::from(c)] = true;
            }
        }

        // Prefer a move-related partner's color if legal and coalescing is enabled.
        let preferred = if coalesce_moves {
            move_partners.get(&v).and_then(|partners| {
                partners.iter().find_map(|p| {
                    let &c = colors.get(p)?;
                    if !forbidden[usize::from(c)] {
                        Some(c)
                    } else {
                        None
                    }
                })
            })
        } else {
            None
        };

        let chosen = match preferred {
            Some(c) => c,
            None => (0..=MAX_GPR)
                .find(|&c| !forbidden[usize::from(c)])
                .ok_or(RegAllocError::SpillRequired { vreg: v })?,
        };
        colors.insert(v, chosen);
        max_color = max_color.max(chosen);
    }

    // Count coalesced self-moves.
    let mut moves_coalesced = 0usize;
    for block in &prog.blocks {
        for &inst in &block.insts {
            if let VInst::Mov {
                dst,
                src: VSrc::Reg(s),
            } = inst
                && colors.get(&dst) == colors.get(&s)
            {
                moves_coalesced += 1;
            }
        }
    }

    let stats = RegAllocStats {
        vregs_allocated: colors.len(),
        physical_gprs_used: if colors.is_empty() { 0 } else { max_color + 1 },
        moves_coalesced,
    };
    Ok((colors, stats))
}

/// Colors virtual registers using Chaitin-Briggs graph coloring with move coalescing enabled.
///
/// # Errors
/// Returns [`RegAllocError`] if register pressure exceeds G13's 128 physical GPRs.
pub fn color_vregs(prog: &VProgram) -> Result<(BTreeMap<VReg, u8>, RegAllocStats), RegAllocError> {
    color_vregs_with_options(prog, true)
}

enum EmitItem {
    Real(AgxInst),
    Jump(usize),
    BranchGe { a: Reg, b: Reg, target: usize },
}

impl EmitItem {
    const fn byte_len(&self) -> usize {
        match self {
            Self::Real(i) => i.byte_len(),
            Self::Jump(_) => 6,
            Self::BranchGe { .. } => 8,
        }
    }
}

/// Runs graph-coloring RA with configurable move coalescing and scoreboard policy, emits physical
/// `AgxInst`s with automatic minimal scoreboard `Wait`s, drops coalesced `Mov rX, rX` self-copies,
/// and patches PC-relative branch offsets.
///
/// # Errors
/// Returns [`RegAllocError`] if coloring fails.
pub fn allocate_and_emit_with_options(
    prog: &VProgram,
    coalesce_moves: bool,
    scoreboard_policy: ScoreboardPolicy,
) -> Result<(Vec<AgxInst>, RegAllocStats), RegAllocError> {
    let (colors, stats) = color_vregs_with_options(prog, coalesce_moves)?;
    let map_r = |v: VReg| -> Reg { Reg::r32(colors.get(&v).copied().unwrap_or(0)) };
    let map_src = |s: VSrc| -> Src {
        match s {
            VSrc::Reg(v) => Src::Reg(map_r(v)),
            VSrc::Uniform(u) => Src::Uniform(u),
            VSrc::Imm16(i) => Src::Imm16(i),
        }
    };
    let map_base = |b: VBase| -> BaseAddr {
        match b {
            VBase::UniformPair(u) => BaseAddr::UniformPair(u),
        }
    };

    let mut items: Vec<EmitItem> = Vec::new();
    let mut block_starts: Vec<usize> = Vec::with_capacity(prog.blocks.len());
    let mut pending_reg_slot: [Option<u8>; 128] = [None; 128];
    let mut pending_mask: u8 = 0;
    let mut next_slot: u8 = 0;

    let wait_slot = |slot: u8,
                     items: &mut Vec<EmitItem>,
                     pending_reg_slot: &mut [Option<u8>; 128],
                     pending_mask: &mut u8| {
        if (*pending_mask & (1u8 << slot)) != 0 {
            items.push(EmitItem::Real(AgxInst::Wait { slot }));
            *pending_mask &= !(1u8 << slot);
            for e in pending_reg_slot.iter_mut() {
                if *e == Some(slot) {
                    *e = None;
                }
            }
        }
    };

    let wait_all = |items: &mut Vec<EmitItem>,
                    pending_reg_slot: &mut [Option<u8>; 128],
                    pending_mask: &mut u8| {
        for s in 0..8u8 {
            wait_slot(s, items, pending_reg_slot, pending_mask);
        }
    };

    let ensure_reg = |r: Reg,
                      items: &mut Vec<EmitItem>,
                      pending_reg_slot: &mut [Option<u8>; 128],
                      pending_mask: &mut u8| {
        if let Some(s) = pending_reg_slot[usize::from(r.index)] {
            wait_slot(s, items, pending_reg_slot, pending_mask);
        }
    };

    let mut uses = Vec::with_capacity(3);
    for (bi, block) in prog.blocks.iter().enumerate() {
        block_starts.push(items.len());

        for &vinst in &block.insts {
            // Drop coalesced `Mov rX, rX`!
            if let VInst::Mov {
                dst,
                src: VSrc::Reg(s),
            } = vinst
                && map_r(dst) == map_r(s)
            {
                continue;
            }

            // Ensure all source and destination physical regs are not pending on an async load.
            uses.clear();
            vinst.uses(&mut uses);
            for &vr in &uses {
                ensure_reg(
                    map_r(vr),
                    &mut items,
                    &mut pending_reg_slot,
                    &mut pending_mask,
                );
            }
            if let Some(d) = vinst.def() {
                ensure_reg(
                    map_r(d),
                    &mut items,
                    &mut pending_reg_slot,
                    &mut pending_mask,
                );
            }

            match vinst {
                VInst::Nop => {}
                VInst::ThreadgroupBarrier => {
                    wait_all(&mut items, &mut pending_reg_slot, &mut pending_mask);
                    items.push(EmitItem::Real(AgxInst::ThreadgroupBarrier));
                }
                VInst::MemoryBarrier { scope } => {
                    wait_all(&mut items, &mut pending_reg_slot, &mut pending_mask);
                    items.push(EmitItem::Real(AgxInst::MemoryBarrier { scope }));
                }
                VInst::MovImm32 { dst, imm } => {
                    items.push(EmitItem::Real(AgxInst::MovImm32 {
                        dst: map_r(dst),
                        imm,
                    }));
                }
                VInst::Mov { dst, src } => {
                    items.push(EmitItem::Real(AgxInst::Mov {
                        dst: map_r(dst),
                        src: map_src(src),
                    }));
                }
                VInst::GetSr { dst, sr } => {
                    items.push(EmitItem::Real(AgxInst::GetSr {
                        dst: map_r(dst),
                        sr,
                    }));
                }
                VInst::IAdd { dst, a, b } => {
                    items.push(EmitItem::Real(AgxInst::IAdd {
                        dst: map_r(dst),
                        a: map_src(a),
                        b: map_src(b),
                    }));
                }
                VInst::IShl { dst, a, shift } => {
                    items.push(EmitItem::Real(AgxInst::IShl {
                        dst: map_r(dst),
                        a: map_r(a),
                        shift,
                    }));
                }
                VInst::IMad { dst, a, b, c } => {
                    items.push(EmitItem::Real(AgxInst::IMad {
                        dst: map_r(dst),
                        a: map_r(a),
                        b: map_r(b),
                        c: map_r(c),
                    }));
                }
                VInst::FAdd { dst, a, b } => {
                    items.push(EmitItem::Real(AgxInst::FAdd {
                        dst: map_r(dst),
                        a: map_r(a),
                        b: map_r(b),
                    }));
                }
                VInst::FMul { dst, a, b } => {
                    items.push(EmitItem::Real(AgxInst::FMul {
                        dst: map_r(dst),
                        a: map_r(a),
                        b: map_r(b),
                    }));
                }
                VInst::FFma { dst, a, b, c } => {
                    items.push(EmitItem::Real(AgxInst::FFma {
                        dst: map_r(dst),
                        a: map_r(a),
                        b: map_r(b),
                        c: map_r(c),
                    }));
                }
                VInst::DeviceLoad {
                    dst,
                    base,
                    index,
                    shift,
                    format,
                } => {
                    let phys_dst = map_r(dst);
                    let slot = match scoreboard_policy {
                        ScoreboardPolicy::RoundRobin => {
                            let s = next_slot & 7;
                            next_slot = next_slot.wrapping_add(1) & 7;
                            wait_slot(s, &mut items, &mut pending_reg_slot, &mut pending_mask);
                            s
                        }
                        ScoreboardPolicy::BatchSlotZero => {
                            if let Some(s) = pending_reg_slot[usize::from(phys_dst.index)] {
                                wait_slot(s, &mut items, &mut pending_reg_slot, &mut pending_mask);
                            }
                            0
                        }
                        ScoreboardPolicy::DualSlot => {
                            if let Some(s) = pending_reg_slot[usize::from(phys_dst.index)] {
                                wait_slot(s, &mut items, &mut pending_reg_slot, &mut pending_mask);
                            }
                            let s = next_slot & 1;
                            next_slot = next_slot.wrapping_add(1) & 1;
                            s
                        }
                    };
                    items.push(EmitItem::Real(AgxInst::DeviceLoad {
                        dst: phys_dst,
                        base: map_base(base),
                        index: map_r(index),
                        shift,
                        format,
                        scoreboard: slot,
                    }));
                    pending_reg_slot[usize::from(phys_dst.index)] = Some(slot);
                    pending_mask |= 1u8 << slot;
                }
                VInst::DeviceStore {
                    src,
                    base,
                    index,
                    shift,
                    format,
                } => {
                    let slot = match scoreboard_policy {
                        ScoreboardPolicy::RoundRobin => {
                            let s = next_slot & 7;
                            next_slot = next_slot.wrapping_add(1) & 7;
                            wait_slot(s, &mut items, &mut pending_reg_slot, &mut pending_mask);
                            s
                        }
                        ScoreboardPolicy::BatchSlotZero => 0,
                        ScoreboardPolicy::DualSlot => {
                            let s = next_slot & 1;
                            next_slot = next_slot.wrapping_add(1) & 1;
                            s
                        }
                    };
                    items.push(EmitItem::Real(AgxInst::DeviceStore {
                        src: map_r(src),
                        base: map_base(base),
                        index: map_r(index),
                        shift,
                        format,
                        scoreboard: slot,
                    }));
                    pending_mask |= 1u8 << slot;
                }
                VInst::LocalLoad {
                    dst,
                    offset,
                    format,
                } => {
                    items.push(EmitItem::Real(AgxInst::LocalLoad {
                        dst: map_r(dst),
                        offset: map_r(offset),
                        format,
                    }));
                }
                VInst::LocalStore {
                    src,
                    offset,
                    format,
                } => {
                    items.push(EmitItem::Real(AgxInst::LocalStore {
                        src: map_r(src),
                        offset: map_r(offset),
                        format,
                    }));
                }
            }
        }

        // Wait on all pending scoreboard slots at block exit before branching or stopping.
        wait_all(&mut items, &mut pending_reg_slot, &mut pending_mask);

        match block.term {
            VTerm::Stop => items.push(EmitItem::Real(AgxInst::Stop)),
            VTerm::Jump(target) => {
                if target != bi + 1 {
                    items.push(EmitItem::Jump(target));
                }
            }
            VTerm::BranchGe { a, b, yes, no } => {
                items.push(EmitItem::BranchGe {
                    a: map_r(a),
                    b: map_r(b),
                    target: yes,
                });
                if no != bi + 1 {
                    items.push(EmitItem::Jump(no));
                }
            }
        }
    }

    // Convert instruction indices to byte offsets in a single forward pass.
    // Consecutive empty blocks may share a start index.
    let mut cursor = 0;
    let mut offset = 0;
    for start in &mut block_starts {
        offset += items[cursor..*start]
            .iter()
            .map(EmitItem::byte_len)
            .sum::<usize>();
        cursor = *start;
        *start = offset;
    }

    // Patch PC-relative branch offsets.
    let mut out = Vec::with_capacity(items.len());
    let mut pc = 0usize;
    for item in &items {
        let len = item.byte_len();
        match *item {
            EmitItem::Real(inst) => out.push(inst),
            EmitItem::Jump(target) => {
                let target_pc = block_starts.get(target).copied().unwrap_or(0);
                let rel = (target_pc as i64 - pc as i64) as i32;
                out.push(AgxInst::JmpExecAny { rel_bytes: rel });
            }
            EmitItem::BranchGe { a, b, target } => {
                let target_pc = block_starts.get(target).copied().unwrap_or(0);
                let rel = (target_pc as i64 - pc as i64) as i32;
                out.push(AgxInst::ICmpGeBranch {
                    a,
                    b,
                    rel_bytes: rel,
                });
            }
        }
        pc += len;
    }

    Ok((out, stats))
}

/// Runs graph-coloring RA with default move coalescing and 8-slot round-robin scoreboards.
///
/// # Errors
/// Returns [`RegAllocError`] if coloring fails.
pub fn allocate_and_emit(prog: &VProgram) -> Result<(Vec<AgxInst>, RegAllocStats), RegAllocError> {
    allocate_and_emit_with_options(prog, true, ScoreboardPolicy::RoundRobin)
}
