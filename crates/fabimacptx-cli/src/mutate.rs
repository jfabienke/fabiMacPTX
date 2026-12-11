// SPDX-License-Identifier: MIT OR Apache-2.0
//! Deterministic PRNG, evolutionary [`Genome`], compiler-knob mutators, crossover, and KIR AST
//! structural mutators for `fabimacptx evolve`.

use std::collections::BTreeMap;

use agx_codegen::{OptTune, SchedulePolicy, ScoreboardPolicy};
use kir::ir::{Alu, Def, Inst, Kernel, Module, Op, Special, Type, Uniformity, ValueId};

/// Deterministic SplitMix64 PRNG (zero external dependencies).
#[derive(Clone, Copy, Debug)]
pub struct Rng {
    state: u64,
}

impl Rng {
    #[must_use]
    pub const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    pub fn gen_range(&mut self, upper: usize) -> usize {
        if upper <= 1 {
            return 0;
        }
        (self.next_u64() as usize) % upper
    }

    pub fn gen_bool(&mut self) -> bool {
        (self.next_u64() & 1) != 0
    }

    pub fn gen_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }
}

/// Discrete mutation operator arms managed by [`Ucb1Bandit`] (ShinkaEvolve-style adaptive search).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum MutatorArm {
    Unroll,
    Peep,
    Sched,
    Sb,
    Coal,
    FuseFma,
    SplitFma,
    Commute,
    SwapAdj,
    CseConst,
    ToggleFtz,
    MarkUnif,
    BlockX,
}

impl MutatorArm {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Unroll => "unroll",
            Self::Peep => "peep",
            Self::Sched => "sched",
            Self::Sb => "sb",
            Self::Coal => "coal",
            Self::FuseFma => "fuse_fma",
            Self::SplitFma => "split_fma",
            Self::Commute => "commute",
            Self::SwapAdj => "swap",
            Self::CseConst => "cse_const",
            Self::ToggleFtz => "ftz",
            Self::MarkUnif => "unif",
            Self::BlockX => "blk",
        }
    }
}

/// Upper Confidence Bound (`UCB1`) bandit over mutation operators.
#[derive(Clone, Debug)]
pub struct Ucb1Bandit {
    arms: Vec<MutatorArm>,
    pulls: Vec<u64>,
    rewards: Vec<f64>,
    total_pulls: u64,
}

impl Ucb1Bandit {
    #[must_use]
    pub fn new(tune_block: bool) -> Self {
        let mut arms = vec![
            MutatorArm::Unroll,
            MutatorArm::Peep,
            MutatorArm::Sched,
            MutatorArm::Sb,
            MutatorArm::Coal,
            MutatorArm::FuseFma,
            MutatorArm::SplitFma,
            MutatorArm::Commute,
            MutatorArm::SwapAdj,
            MutatorArm::CseConst,
            MutatorArm::ToggleFtz,
            MutatorArm::MarkUnif,
        ];
        if tune_block {
            arms.push(MutatorArm::BlockX);
        }
        let n = arms.len();
        Self {
            arms,
            pulls: vec![0; n],
            rewards: vec![0.0; n],
            total_pulls: 0,
        }
    }

    pub fn select(&self, rng: &mut Rng) -> usize {
        let unpulled: Vec<usize> = self
            .pulls
            .iter()
            .enumerate()
            .filter_map(|(i, &p)| (p == 0).then_some(i))
            .collect();
        if !unpulled.is_empty() {
            return unpulled[rng.gen_range(unpulled.len())];
        }
        let log_t = (self.total_pulls.max(1) as f64).ln();
        let mut best_idx = 0usize;
        let mut best_score = f64::NEG_INFINITY;
        for i in 0..self.arms.len() {
            let p = self.pulls[i] as f64;
            let mean = self.rewards[i] / p;
            let bonus = (2.0 * log_t / p).sqrt();
            let jitter = rng.gen_f64() * 1e-6;
            let score = mean + bonus + jitter;
            if score > best_score {
                best_score = score;
                best_idx = i;
            }
        }
        best_idx
    }

    #[must_use]
    pub fn arm(&self, idx: usize) -> MutatorArm {
        self.arms.get(idx).copied().unwrap_or(MutatorArm::Sb)
    }

    pub fn record(&mut self, idx: usize, reward: f64) {
        if idx < self.arms.len() {
            self.pulls[idx] += 1;
            self.rewards[idx] += reward;
            self.total_pulls += 1;
        }
    }

    #[must_use]
    pub fn top_arms(&self, limit: usize) -> Vec<(&'static str, u64, f64)> {
        let mut items: Vec<(&'static str, u64, f64)> = self
            .arms
            .iter()
            .enumerate()
            .filter(|&(i, _)| self.pulls[i] > 0)
            .map(|(i, a)| {
                let p = self.pulls[i];
                (a.as_str(), p, self.rewards[i] / (p as f64))
            })
            .collect();
        items.sort_by(|a, b| {
            b.2.total_cmp(&a.2)
                .then_with(|| b.1.cmp(&a.1))
                .then_with(|| a.0.cmp(b.0))
        });
        items.truncate(limit);
        items
    }
}

/// Complete evolvable kernel candidate: KIR module + Apple G13 backend tuning knobs + optional
/// launch threadgroup width.
#[derive(Clone, Debug)]
pub struct Genome {
    pub module: Module,
    pub tune: OptTune,
    pub block_x: Option<u32>,
    pub lineage: String,
}

const UNROLL_CHOICES: [usize; 4] = [1, 2, 4, 8];
const SCHED_CHOICES: [SchedulePolicy; 4] = [
    SchedulePolicy::CriticalPath,
    SchedulePolicy::MinRegPressure,
    SchedulePolicy::LoadHoist,
    SchedulePolicy::ProgramOrder,
];
const SCOREBOARD_CHOICES: [ScoreboardPolicy; 3] = [
    ScoreboardPolicy::RoundRobin,
    ScoreboardPolicy::BatchSlotZero,
    ScoreboardPolicy::DualSlot,
];
const BLOCK_X_CHOICES: [u32; 4] = [32, 64, 128, 256];

/// Mutates one compiler tuning knob on `tune` and returns a concise tag describing the mutation.
pub fn mutate_tune(tune: &mut OptTune, rng: &mut Rng) -> &'static str {
    match rng.gen_range(5) {
        0 => {
            let next = UNROLL_CHOICES[rng.gen_range(UNROLL_CHOICES.len())];
            tune.unroll_factor = next;
            "unroll"
        }
        1 => {
            tune.peephole = !tune.peephole;
            "peep"
        }
        2 => {
            let next = SCHED_CHOICES[rng.gen_range(SCHED_CHOICES.len())];
            tune.schedule = next;
            "sched"
        }
        3 => {
            let next = SCOREBOARD_CHOICES[rng.gen_range(SCOREBOARD_CHOICES.len())];
            tune.scoreboard = next;
            "sb"
        }
        _ => {
            tune.coalesce_moves = !tune.coalesce_moves;
            "coal"
        }
    }
}

/// Crosses over two parent genomes: combines structural KIR from `a` with blended compiler knobs
/// from `a` and `b`.
#[must_use]
pub fn crossover_genomes(a: &Genome, b: &Genome, rng: &mut Rng) -> Genome {
    let tune = OptTune {
        unroll_factor: if rng.gen_bool() {
            a.tune.unroll_factor
        } else {
            b.tune.unroll_factor
        },
        peephole: if rng.gen_bool() {
            a.tune.peephole
        } else {
            b.tune.peephole
        },
        schedule: if rng.gen_bool() {
            a.tune.schedule
        } else {
            b.tune.schedule
        },
        scoreboard: if rng.gen_bool() {
            a.tune.scoreboard
        } else {
            b.tune.scoreboard
        },
        coalesce_moves: if rng.gen_bool() {
            a.tune.coalesce_moves
        } else {
            b.tune.coalesce_moves
        },
    };
    let block_x = if rng.gen_bool() { a.block_x } else { b.block_x };
    Genome {
        module: a.module.clone(),
        tune,
        block_x,
        lineage: format!("xover({}+{})", short_tag(&a.lineage), short_tag(&b.lineage)),
    }
}

fn short_tag(s: &str) -> &str {
    s.rsplit('>').next().unwrap_or(s)
}

/// Applies a specific bandit-selected [`MutatorArm`] to `parent` (with a 25% chance of pairing a
/// secondary compiler-knob tweak so compound improvements remain reachable).
#[must_use]
pub fn mutate_genome_with_arm(
    parent: &Genome,
    kernel_idx: usize,
    arm: MutatorArm,
    rng: &mut Rng,
) -> Genome {
    let mut child = parent.clone();
    let mut tags: Vec<&'static str> = Vec::new();

    match arm {
        MutatorArm::Unroll => {
            child.tune.unroll_factor = UNROLL_CHOICES[rng.gen_range(UNROLL_CHOICES.len())];
            tags.push("unroll");
        }
        MutatorArm::Peep => {
            child.tune.peephole = !child.tune.peephole;
            tags.push("peep");
        }
        MutatorArm::Sched => {
            child.tune.schedule = SCHED_CHOICES[rng.gen_range(SCHED_CHOICES.len())];
            tags.push("sched");
        }
        MutatorArm::Sb => {
            child.tune.scoreboard = SCOREBOARD_CHOICES[rng.gen_range(SCOREBOARD_CHOICES.len())];
            tags.push("sb");
        }
        MutatorArm::Coal => {
            child.tune.coalesce_moves = !child.tune.coalesce_moves;
            tags.push("coal");
        }
        MutatorArm::BlockX => {
            child.block_x = Some(BLOCK_X_CHOICES[rng.gen_range(BLOCK_X_CHOICES.len())]);
            tags.push("blk");
        }
        MutatorArm::FuseFma
        | MutatorArm::SplitFma
        | MutatorArm::Commute
        | MutatorArm::SwapAdj
        | MutatorArm::CseConst
        | MutatorArm::ToggleFtz
        | MutatorArm::MarkUnif => {
            if let Some(k) = child.module.kernels.get_mut(kernel_idx) {
                let applied = match arm {
                    MutatorArm::FuseFma => kir_fuse_mul_add(k, rng),
                    MutatorArm::SplitFma => kir_split_fma(k, rng),
                    MutatorArm::Commute => kir_commute_alu(k, rng),
                    MutatorArm::SwapAdj => kir_swap_adjacent(k, rng),
                    MutatorArm::CseConst => kir_cse_constants(k, rng),
                    MutatorArm::ToggleFtz => kir_toggle_ftz(k, rng),
                    MutatorArm::MarkUnif => kir_mark_uniformity(k, rng),
                    _ => None,
                };
                if let Some(tag) = applied {
                    tags.push(tag);
                }
            }
        }
    }

    if rng.gen_range(4) == 0 || tags.is_empty() {
        tags.push(mutate_tune(&mut child.tune, rng));
    }

    let suffix = tags.join("+");
    let mut lineage = if parent.lineage.len() > 48 {
        short_tag(&parent.lineage).to_owned()
    } else {
        parent.lineage.clone()
    };
    lineage.push('>');
    lineage.push_str(&suffix);
    child.lineage = lineage;
    child
}

fn max_value_id(kernel: &Kernel) -> u32 {
    let mut mx = 0u32;
    for b in &kernel.blocks {
        for a in &b.args {
            mx = mx.max(a.id.0);
        }
        for inst in &b.insts {
            for r in &inst.results {
                mx = mx.max(r.id.0);
            }
        }
    }
    mx
}

fn count_value_uses(kernel: &Kernel) -> BTreeMap<ValueId, usize> {
    let mut uses = BTreeMap::new();
    for b in &kernel.blocks {
        for inst in &b.insts {
            for &a in &inst.args {
                *uses.entry(a).or_insert(0) += 1;
            }
        }
        match &b.term {
            kir::ir::Terminator::Branch(e) => {
                for &a in &e.args {
                    *uses.entry(a).or_insert(0) += 1;
                }
            }
            kir::ir::Terminator::Cond { pred, yes, no } => {
                *uses.entry(*pred).or_insert(0) += 1;
                for &a in &yes.args {
                    *uses.entry(a).or_insert(0) += 1;
                }
                for &a in &no.args {
                    *uses.entry(a).or_insert(0) += 1;
                }
            }
            kir::ir::Terminator::Return | kir::ir::Terminator::Unreachable => {}
        }
    }
    uses
}

fn replace_value_uses(kernel: &mut Kernel, from: ValueId, to: ValueId) {
    for b in &mut kernel.blocks {
        for inst in &mut b.insts {
            for a in &mut inst.args {
                if *a == from {
                    *a = to;
                }
            }
        }
        match &mut b.term {
            kir::ir::Terminator::Branch(e) => {
                for a in &mut e.args {
                    if *a == from {
                        *a = to;
                    }
                }
            }
            kir::ir::Terminator::Cond { pred, yes, no } => {
                if *pred == from {
                    *pred = to;
                }
                for a in &mut yes.args {
                    if *a == from {
                        *a = to;
                    }
                }
                for a in &mut no.args {
                    if *a == from {
                        *a = to;
                    }
                }
            }
            kir::ir::Terminator::Return | kir::ir::Terminator::Unreachable => {}
        }
    }
}

fn is_side_effect_op(op: &Op) -> bool {
    matches!(
        op,
        Op::Store(_)
            | Op::Fence(_)
            | Op::Barrier { .. }
            | Op::WarpBarrier
            | Op::Atomic { .. }
            | Op::AsyncCopy { .. }
            | Op::AsyncCommit
            | Op::AsyncWait(_)
            | Op::Trap
            | Op::NanoSleep
    )
}

fn inst_is_memory(op: &Op) -> bool {
    matches!(op, Op::Load(_) | Op::Store(_) | Op::Atomic { .. })
}

fn kir_fuse_mul_add(kernel: &mut Kernel, _rng: &mut Rng) -> Option<&'static str> {
    let uses = count_value_uses(kernel);
    for b in &mut kernel.blocks {
        for i in 0..b.insts.len() {
            let (mul_def, mul_a, mul_b, mul_ty, mul_signed, mul_signed_rhs, mul_float) = {
                let inst = &b.insts[i];
                let Op::Alu {
                    kind: Alu::Mul,
                    signed,
                    signed_rhs,
                    float,
                } = inst.op
                else {
                    continue;
                };
                if inst.results.len() != 1 || inst.args.len() != 2 {
                    continue;
                }
                let def = inst.results[0];
                if !matches!(
                    def.ty,
                    Type::Scalar(kir::ir::Scalar::F32 | kir::ir::Scalar::F16)
                ) {
                    continue;
                }
                (
                    def.id,
                    inst.args[0],
                    inst.args[1],
                    def.ty,
                    signed,
                    signed_rhs,
                    float,
                )
            };

            if uses.get(&mul_def).copied().unwrap_or(0) != 1 {
                continue;
            }
            for j in (i + 1)..b.insts.len() {
                let inst = &b.insts[j];
                let Op::Alu {
                    kind: Alu::Add,
                    signed,
                    signed_rhs,
                    float,
                } = inst.op
                else {
                    continue;
                };
                if inst.results.len() != 1
                    || inst.args.len() != 2
                    || inst.results[0].ty != mul_ty
                    || signed != mul_signed
                    || signed_rhs != mul_signed_rhs
                {
                    continue;
                }
                let add_other = if inst.args[0] == mul_def {
                    inst.args[1]
                } else if inst.args[1] == mul_def {
                    inst.args[0]
                } else {
                    continue;
                };
                let mut fused_float = float;
                fused_float.ftz = float.ftz || mul_float.ftz;
                b.insts[j].op = Op::Alu {
                    kind: Alu::Fma,
                    signed,
                    signed_rhs,
                    float: fused_float,
                };
                b.insts[j].args = vec![mul_a, mul_b, add_other];
                b.insts.remove(i);
                return Some("fuse_fma");
            }
        }
    }
    None
}

fn kir_split_fma(kernel: &mut Kernel, rng: &mut Rng) -> Option<&'static str> {
    let mut sites: Vec<(usize, usize)> = Vec::new();
    for (bi, b) in kernel.blocks.iter().enumerate() {
        for (ii, inst) in b.insts.iter().enumerate() {
            if matches!(inst.op, Op::Alu { kind: Alu::Fma, .. })
                && inst.results.len() == 1
                && inst.args.len() == 3
            {
                sites.push((bi, ii));
            }
        }
    }
    if sites.is_empty() {
        return None;
    }
    let (bi, ii) = sites[rng.gen_range(sites.len())];
    let fresh_id = ValueId(max_value_id(kernel) + 1);
    let inst = &kernel.blocks[bi].insts[ii];
    let Op::Alu {
        signed,
        signed_rhs,
        float,
        ..
    } = inst.op
    else {
        return None;
    };
    let res = inst.results[0];
    let a = inst.args[0];
    let b = inst.args[1];
    let c = inst.args[2];
    let mul_inst = Inst {
        results: vec![Def {
            id: fresh_id,
            ty: res.ty,
            uniformity: res.uniformity,
        }],
        op: Op::Alu {
            kind: Alu::Mul,
            signed,
            signed_rhs,
            float,
        },
        args: vec![a, b],
    };
    let add_inst = Inst {
        results: vec![res],
        op: Op::Alu {
            kind: Alu::Add,
            signed,
            signed_rhs,
            float,
        },
        args: vec![fresh_id, c],
    };
    kernel.blocks[bi].insts[ii] = add_inst;
    kernel.blocks[bi].insts.insert(ii, mul_inst);
    Some("split_fma")
}

fn kir_commute_alu(kernel: &mut Kernel, rng: &mut Rng) -> Option<&'static str> {
    let mut sites: Vec<(usize, usize)> = Vec::new();
    for (bi, b) in kernel.blocks.iter().enumerate() {
        for (ii, inst) in b.insts.iter().enumerate() {
            if let Op::Alu { kind, .. } = inst.op
                && matches!(
                    kind,
                    Alu::Add | Alu::Mul | Alu::Fma | Alu::And | Alu::Or | Alu::Xor
                )
                && inst.args.len() >= 2
                && inst.args[0] != inst.args[1]
            {
                sites.push((bi, ii));
            }
        }
    }
    if sites.is_empty() {
        return None;
    }
    let (bi, ii) = sites[rng.gen_range(sites.len())];
    kernel.blocks[bi].insts[ii].args.swap(0, 1);
    Some("commute")
}

fn kir_swap_adjacent(kernel: &mut Kernel, rng: &mut Rng) -> Option<&'static str> {
    let mut sites: Vec<(usize, usize)> = Vec::new();
    for (bi, b) in kernel.blocks.iter().enumerate() {
        for ii in 0..b.insts.len().saturating_sub(1) {
            let a = &b.insts[ii];
            let c = &b.insts[ii + 1];
            if is_side_effect_op(&a.op) || is_side_effect_op(&c.op) {
                continue;
            }
            if inst_is_memory(&a.op) && inst_is_memory(&c.op) {
                continue;
            }
            let dep = a.results.iter().any(|r| c.args.contains(&r.id));
            if !dep {
                sites.push((bi, ii));
            }
        }
    }
    if sites.is_empty() {
        return None;
    }
    let (bi, ii) = sites[rng.gen_range(sites.len())];
    kernel.blocks[bi].insts.swap(ii, ii + 1);
    Some("swap")
}

fn kir_cse_constants(kernel: &mut Kernel, _rng: &mut Rng) -> Option<&'static str> {
    let mut to_replace: Option<(usize, usize, ValueId, ValueId)> = None;
    'outer: for (bi, b) in kernel.blocks.iter().enumerate() {
        let mut seen: Vec<(u64, Type, ValueId)> = Vec::new();
        for (ii, inst) in b.insts.iter().enumerate() {
            if let Op::Const(v) = inst.op
                && inst.results.len() == 1
            {
                let ty = inst.results[0].ty;
                if let Some(&(_, _, prev)) = seen.iter().find(|&&(sv, sty, _)| sv == v && sty == ty)
                {
                    to_replace = Some((bi, ii, inst.results[0].id, prev));
                    break 'outer;
                }
                seen.push((v, ty, inst.results[0].id));
            }
        }
    }
    if let Some((bi, ii, dup_id, canon_id)) = to_replace {
        kernel.blocks[bi].insts.remove(ii);
        replace_value_uses(kernel, dup_id, canon_id);
        return Some("cse_const");
    }
    None
}

fn kir_toggle_ftz(kernel: &mut Kernel, rng: &mut Rng) -> Option<&'static str> {
    let mut sites: Vec<(usize, usize)> = Vec::new();
    for (bi, b) in kernel.blocks.iter().enumerate() {
        for (ii, inst) in b.insts.iter().enumerate() {
            if matches!(inst.op, Op::Alu { .. })
                && inst
                    .results
                    .first()
                    .is_some_and(|d| matches!(d.ty, Type::Scalar(kir::ir::Scalar::F32)))
            {
                sites.push((bi, ii));
            }
        }
    }
    if sites.is_empty() {
        return None;
    }
    let (bi, ii) = sites[rng.gen_range(sites.len())];
    if let Op::Alu { ref mut float, .. } = kernel.blocks[bi].insts[ii].op {
        float.ftz = !float.ftz;
        return Some("ftz");
    }
    None
}

fn kir_mark_uniformity(kernel: &mut Kernel, _rng: &mut Rng) -> Option<&'static str> {
    for b in &mut kernel.blocks {
        for inst in &mut b.insts {
            let is_uniform_op = matches!(
                inst.op,
                Op::Const(_)
                    | Op::Special(
                        Special::NtidX
                            | Special::NtidY
                            | Special::NtidZ
                            | Special::CtaidX
                            | Special::CtaidY
                            | Special::CtaidZ
                            | Special::NctaidX
                            | Special::NctaidY
                            | Special::NctaidZ
                    )
            );
            if is_uniform_op {
                for r in &mut inst.results {
                    if r.uniformity == Uniformity::Unknown {
                        r.uniformity = Uniformity::Uniform;
                        return Some("unif");
                    }
                }
            }
        }
    }
    None
}
