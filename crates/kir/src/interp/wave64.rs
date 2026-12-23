// SPDX-License-Identifier: MIT OR Apache-2.0
//! Functional SIMT execution with one 64-bit issue mask per physical wave.
//! Shares scalar operations, memory and SSA edge copies with the KIR reference.
//! The scheduler and all subgroup operations are separate from its warp loop.
use super::{Cta, Engine, Pc, Value, execute_grid, integer_alu};
use crate::interp::Launch;
use crate::ir::{
    Barrier, Float, Inst, Op, Ordering, Scalar, Scope, Shuffle, Special, Terminator, Type, Vote,
};
use crate::requirements::KernelRequirements;
use crate::{Error, error, softfloat};

const WIDTH: usize = 64;

/// Counts physical waves and issues across the grid, never GPU cycles.
/// Workgroup barriers count releases. Other operations count masked issues.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Stats {
    pub waves: u64,
    pub partial_waves: u64,
    pub issues: u64,
    pub divergent_branches: u64,
    pub votes: u64,
    pub shuffles: u64,
    pub reductions: u64,
    pub matches: u64,
    pub warp_barriers: u64,
    pub workgroup_barriers: u64,
    pub texture_samples: u64,
    pub surface_addresses: u64,
    pub volatile_accesses: u64,
    pub ordered_accesses: u64,
    pub fences: u64,
    /// Bytes in a single workgroup allocation, including reserved storage.
    pub shared_bytes: usize,
}

/// Execute a verified entry over an already packed memory image. The caller
/// owns the image, including partial writes on error. Use kir-eval for profile
/// checks, fresh input buffers and differential validation.
pub fn run(
    req: &KernelRequirements<'_>,
    launch: Launch,
    params: &[u8],
    global: &mut [u8],
    constant: &[u8],
) -> Result<Stats, Error> {
    let image = 0..global.len();
    run_with_resources(
        req,
        launch,
        params,
        global,
        constant,
        std::slice::from_ref(&image),
    )
}

/// Bound descriptors and their payloads by buffer ranges in the global image.
pub fn run_with_resources(
    req: &KernelRequirements<'_>,
    launch: Launch,
    params: &[u8],
    global: &mut [u8],
    constant: &[u8],
    resources: &[std::ops::Range<usize>],
) -> Result<Stats, Error> {
    let mut stats = Stats::default();
    execute_grid(
        req.kernel(),
        launch,
        params,
        global,
        constant,
        req.mode(),
        Engine::Wave64(&mut stats, resources),
    )?;
    Ok(stats)
}

#[derive(Clone, Copy)]
struct Path {
    pc: Pc,
    mask: u64,
    // Stop before this block. A single continuation on the stack owns the join.
    stop: Option<usize>,
}

struct Wave {
    base: usize,
    live: u64,
    paths: Vec<Path>,
    waiting: Option<Pc>,
}

fn lanes(mut mask: u64) -> impl Iterator<Item = usize> {
    std::iter::from_fn(move || {
        if mask == 0 {
            return None;
        }
        let bit = mask.trailing_zeros();
        mask &= mask - 1;
        Some(bit as usize)
    })
}

pub(super) fn execute_cta(
    cta: &mut Cta<'_>,
    remaining: &mut u64,
    stats: &mut Stats,
) -> Result<(), Error> {
    stats.shared_bytes = cta.shared.len();
    let mut waves = Vec::new();
    for base in (0..cta.threads.len()).step_by(WIDTH) {
        let count = (cta.threads.len() - base).min(WIDTH);
        let live = u64::MAX >> (WIDTH - count);
        stats.waves += 1;
        stats.partial_waves += u64::from(count < WIDTH);
        waves.push(Wave {
            base,
            live,
            paths: vec![Path {
                pc: Pc::default(),
                mask: live,
                stop: None,
            }],
            waiting: None,
        });
    }
    let mut active = Vec::with_capacity(WIDTH);
    let mut operands = Vec::with_capacity(4);
    loop {
        // Issue at most one instruction per ready wave per round. Each wave
        // parks independently until all live waves reach the same CTA barrier.
        for wave in &mut waves {
            if wave.waiting.is_some() || wave.live == 0 {
                continue;
            }
            let mut path = wave
                .paths
                .pop()
                .ok_or_else(|| error("wave64 lost a live path"))?;
            path.mask &= wave.live;
            if path.mask == 0 {
                continue;
            }
            *remaining = remaining
                .checked_sub(1)
                .ok_or_else(|| error("wave64 execution step budget exhausted"))?;
            stats.issues += 1;
            cta.clock = cta.launch.step_limit - *remaining;
            active.clear();
            active.extend(lanes(path.mask).map(|p| wave.base + p));
            let pc = path.pc;
            wave.issue(cta, path, &active, &mut operands, stats)
                .map_err(|e| {
                    error(format!(
                        "{} CTA {:?} wave64 {} ^{}:{} mask {:#018x}: {e}",
                        cta.kernel.name,
                        cta.group,
                        wave.base / WIDTH,
                        pc.block,
                        pc.inst,
                        path.mask
                    ))
                })?;
        }
        if waves.iter().all(|w| w.live == 0) {
            return Ok(());
        }
        if waves.iter().all(|w| w.live == 0 || w.waiting.is_some()) {
            release_workgroup(cta, &mut waves)?;
            stats.workgroup_barriers += 1;
        }
    }
}

fn release_workgroup(cta: &mut Cta<'_>, waves: &mut [Wave]) -> Result<(), Error> {
    let pc = waves
        .iter()
        .find_map(|wave| wave.waiting)
        .ok_or_else(|| error("no wave waiting at workgroup barrier"))?;
    let inst = &cta.kernel.blocks[pc.block].insts[pc.inst];
    let Op::Barrier { kind, .. } = inst.op else {
        return Err(error("invalid workgroup barrier site"));
    };
    let mut id = None;
    let (mut votes, mut count) = (0_u64, 0_u64);
    for wave in waves.iter().filter(|w| w.live != 0) {
        if wave.waiting != Some(pc) {
            return Err(error(format!(
                "wave64 CTA {:?} reached different workgroup barrier sites",
                cta.group
            )));
        }
        for lane in lanes(wave.live).map(|p| wave.base + p) {
            let current = cta.registers.get(lane, inst.args[0]).bits()?;
            if current > 15 || id.replace(current).is_some_and(|old| old != current) {
                return Err(error("invalid or inconsistent workgroup barrier ID"));
            }
            if kind != Barrier::Sync {
                votes += u64::from(cta.registers.get(lane, inst.args[1]).bits()? != 0);
            }
            count += 1;
        }
    }
    let value = match kind {
        Barrier::Sync => None,
        Barrier::Popc => Some(votes),
        Barrier::And => Some(u64::from(votes == count)),
        Barrier::Or => Some(u64::from(votes != 0)),
        Barrier::Arrive => return Err(error("nonblocking workgroup barrier")),
    };
    for wave in waves {
        wave.waiting = None;
        for p in lanes(wave.live) {
            cta.complete(wave.base + p, &inst.results, value.map(Value::Bits));
        }
    }
    Ok(())
}

impl Wave {
    fn issue(
        &mut self,
        cta: &mut Cta<'_>,
        mut path: Path,
        active: &[usize],
        operands: &mut Vec<Value>,
        stats: &mut Stats,
    ) -> Result<(), Error> {
        let block = &cta.kernel.blocks[path.pc.block];
        if let Some(inst) = block.insts.get(path.pc.inst) {
            match inst.op {
                Op::Barrier {
                    kind: Barrier::Sync | Barrier::Popc | Barrier::And | Barrier::Or,
                    counted: false,
                    ..
                } => {
                    // Even an unaligned sync is accepted only when all live
                    // lanes in a wave arrive together at one CTA-wide site.
                    if path.mask != self.live {
                        return Err(error("divergent workgroup barrier"));
                    }
                    self.waiting = Some(path.pc);
                }
                Op::Barrier { .. } => return Err(error("unsupported wave64 workgroup barrier")),
                _ if inst.op.observes_subgroup() => self.collective(cta, inst, path.mask, stats)?,
                _ => {
                    match inst.op {
                        Op::Sample(_) => stats.texture_samples += 1,
                        Op::SurfaceAddress(_) => stats.surface_addresses += 1,
                        // Ordinary memory is immediately visible. No queue
                        // needs flushing at a fence. Async copies retain their
                        // separate commit/wait protocol.
                        Op::Load(m)
                        | Op::Store(m)
                        | Op::Atomic { memory: m, .. }
                        | Op::Fence(m) => {
                            if !matches!(m.scope, Scope::Cta | Scope::Gpu) {
                                return Err(error("wave64 cannot synchronize external observers"));
                            }
                            match m.order {
                                Ordering::Volatile => stats.volatile_accesses += 1,
                                Ordering::Relaxed => {}
                                _ if matches!(inst.op, Op::Fence(_)) => stats.fences += 1,
                                _ => stats.ordered_accesses += 1,
                            }
                        }
                        _ => {}
                    }
                    cta.issue(path.pc, active, operands)?;
                }
            }
            path.pc.inst += 1;
            self.paths.push(path);
            return Ok(());
        }

        match &block.term {
            Terminator::Return => {
                self.live &= !path.mask;
                for &lane in active {
                    cta.threads[lane].pc = None;
                }
            }
            Terminator::Unreachable => return Err(error("reached unreachable terminator")),
            Terminator::Branch(edge) => {
                for &lane in active {
                    cta.enter(lane, edge);
                }
                self.schedule(edge.target.0, path.mask, path.stop);
            }
            Terminator::Cond { pred, yes, no } => {
                let mut taken = 0;
                for &lane in active {
                    let test = cta.registers.get(lane, *pred).bits()? != 0;
                    if test {
                        taken |= 1_u64 << (lane - self.base);
                    }
                    cta.enter(lane, if test { yes } else { no });
                }
                if yes.target == no.target {
                    self.schedule(yes.target.0, path.mask, path.stop);
                    return Ok(());
                }
                let other = path.mask & !taken;
                let mut stop = path.stop;
                if taken != 0 && other != 0 {
                    stats.divergent_branches += 1;
                    if let Some(join) = cta.joins[path.pc.block] {
                        self.schedule(join, path.mask, path.stop);
                        stop = Some(join);
                    }
                }
                self.schedule(no.target.0, other, stop);
                self.schedule(yes.target.0, taken, stop);
            }
        }
        Ok(())
    }

    fn schedule(&mut self, block: usize, mask: u64, stop: Option<usize>) {
        if mask != 0 && Some(block) != stop {
            self.paths.push(Path {
                pc: Pc { block, inst: 0 },
                mask,
                stop,
            });
        }
    }

    fn collective(
        &self,
        cta: &mut Cta<'_>,
        inst: &Inst,
        active: u64,
        stats: &mut Stats,
    ) -> Result<(), Error> {
        // All reads use the original SSA operands. The verifier guarantees
        // distinct result IDs, so completing a peer cannot overwrite its input.
        let mut ballot = 0_u64;
        match inst.op {
            Op::Special(s) => {
                for p in lanes(active) {
                    let id = (p & 31) as u32;
                    let bit = 1u32 << id;
                    let v = match s {
                        Special::LaneId => id,
                        Special::WarpId => ((self.base + p) >> 5) as u32,
                        Special::NWarpId => cta.threads.len().div_ceil(32) as u32,
                        Special::WarpSize => 32,
                        Special::LaneMaskEq => bit,
                        Special::LaneMaskLt => bit - 1,
                        Special::LaneMaskLe => bit | (bit - 1),
                        Special::LaneMaskGe => !(bit - 1),
                        Special::LaneMaskGt => !(bit | (bit - 1)),
                        _ => return Err(error("unknown wave64 subgroup register")),
                    };
                    cta.complete(self.base + p, &inst.results, [Value::Bits(u64::from(v))]);
                }
                return Ok(());
            }
            Op::ActiveMask => {
                for p in lanes(active) {
                    let half = (active >> (p & 32)) as u32;
                    cta.complete(self.base + p, &inst.results, [Value::Bits(u64::from(half))]);
                }
                return Ok(());
            }
            Op::Vote(_) => {
                stats.votes += 1;
                for p in lanes(active) {
                    if cta.registers.get(self.base + p, inst.args[0]).bits()? != 0 {
                        ballot |= 1u64 << p;
                    }
                }
            }
            Op::Shuffle(_) => stats.shuffles += 1,
            Op::Redux { .. } => stats.reductions += 1,
            Op::Match { .. } => stats.matches += 1,
            Op::WarpBarrier => stats.warp_barriers += 1,
            _ => return Err(error("unsupported wave64 collective")),
        }

        let mask_arg = inst.args[inst.args.len() - 1];
        let mut pending = active;
        while pending != 0 {
            let first = pending.trailing_zeros() as usize;
            let half = first & 32;
            let mask = cta.registers.get(self.base + first, mask_arg).bits()? as u32;
            // Clip only nonexistent and exited lanes. Silently intersecting
            // with the issue mask would invent a divergent rendezvous.
            let members = (u64::from(mask) << half) & self.live;
            if members & (1u64 << first) == 0 {
                return Err(error("wave64 caller is outside its member mask"));
            }
            if members & !pending != 0 {
                return Err(error("wave64 requires converged participants at one site"));
            }
            for p in lanes(members) {
                if cta.registers.get(self.base + p, mask_arg).bits()? as u32 != mask {
                    return Err(error("inconsistent wave64 member masks"));
                }
            }
            pending &= !members;
            let result = match inst.op {
                Op::Vote(kind) => {
                    let voted = ballot & members;
                    match kind {
                        Vote::Ballot => voted >> half,
                        Vote::Any => u64::from(voted != 0),
                        Vote::All => u64::from(voted == members),
                        Vote::Uni => u64::from(voted == 0 || voted == members),
                    }
                }
                Op::Redux { kind, signed } => {
                    let mut acc = cta.registers.get(self.base + first, inst.args[0]).bits()?;
                    for p in lanes(members).skip(1) {
                        let value = cta.registers.get(self.base + p, inst.args[0]).bits()?;
                        acc = if inst.results[0].ty == Type::Scalar(Scalar::F32) {
                            softfloat::arithmetic(
                                Scalar::F32,
                                kind,
                                &[acc, value],
                                Float::default(),
                            )
                        } else {
                            integer_alu(kind, &[acc, value], 32, signed, false)
                        };
                    }
                    acc
                }
                _ => 0,
            };
            for p in lanes(members) {
                let lane = self.base + p;
                if let Op::Shuffle(mode) = inst.op {
                    let offset = cta.registers.get(lane, inst.args[1]).bits()? as usize & 31;
                    let ctrl = cta.registers.get(lane, inst.args[2]).bits()? as usize;
                    let segment = (ctrl >> 8) & 31;
                    let base = half | (p & segment);
                    let limit = base | (ctrl & 31 & !segment);
                    let source = match mode {
                        Shuffle::Idx => base | (offset & !segment),
                        Shuffle::Bfly => p ^ offset,
                        Shuffle::Down | Shuffle::DownZero => p + offset,
                        Shuffle::Up => p.wrapping_sub(offset),
                    };
                    let valid = if mode == Shuffle::Up {
                        source <= p && source >= limit
                    } else {
                        source <= limit
                    };
                    let value = if valid && members & (1u64 << source) != 0 {
                        cta.registers.get(self.base + source, inst.args[0]).clone()
                    } else if valid && mode == Shuffle::DownZero {
                        Value::Bits(0)
                    } else {
                        cta.registers.get(lane, inst.args[0]).clone()
                    };
                    cta.complete(lane, &inst.results, [value, Value::Bits(u64::from(valid))]);
                } else if let Op::Match { all } = inst.op {
                    let key = cta.registers.get(lane, inst.args[0]).bits()?;
                    let mut peers = 0_u64;
                    for peer in lanes(members) {
                        if cta.registers.get(self.base + peer, inst.args[0]).bits()? == key {
                            peers |= 1_u64 << peer;
                        }
                    }
                    let uniform = peers == members;
                    let mask = if all && !uniform { 0 } else { peers >> half };
                    let results = std::iter::once(Value::Bits(mask))
                        .chain(all.then_some(Value::Bits(u64::from(uniform))));
                    cta.complete(lane, &inst.results, results);
                } else if inst.op == Op::WarpBarrier {
                    cta.threads[lane].advance();
                } else {
                    cta.complete(lane, &inst.results, [Value::Bits(result)]);
                }
            }
        }
        Ok(())
    }
}
