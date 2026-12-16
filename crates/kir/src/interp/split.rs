// SPDX-License-Identifier: MIT OR Apache-2.0
//! Specialize split barriers for audited single-CTA launches.
//! The CPU still executes every arrival, poll and copy in the original.
use super::{Error, FloatMode, Launch, MemoryAudit, Pc, Value, error, execute, resolve_address};
use crate::ir::{
    Atomic, Barrier, Cmp, Def, Inst, Kernel, Memory, Op, Ordering, Scope, Space, Type,
};
use std::collections::{BTreeMap, BTreeSet};

mod pipeline;

fn check(ok: bool, msg: &str) -> Result<(), Error> {
    if ok {
        Ok(())
    } else {
        Err(error(format!("collective split barrier: {msg}")))
    }
}

fn cta_barrier(id: u32) -> [Inst; 2] {
    let zero = Def::new(id, Type::I32);
    [
        Inst {
            op: Op::Const(0),
            args: vec![],
            results: vec![zero],
        },
        Inst {
            op: Op::Barrier {
                kind: Barrier::Sync,
                counted: false,
                aligned: true,
            },
            args: vec![zero.id],
            results: vec![],
        },
    ]
}

struct Audit {
    threads: usize,
    sites: [Pc; 4],
    // Per lane: arrival, successful poll, arrival, successful poll.
    synced: Vec<bool>,
    grid_barriers: Vec<[u8; 2]>,
    grid_address: Option<u64>,
    grid_events: usize,
    stage: Vec<usize>,
    arrivals: [usize; 2],
    init: [Option<Pc>; 2],
    loads: BTreeSet<(usize, usize)>,
    other: BTreeSet<(usize, usize)>,
}

impl MemoryAudit for Audit {
    fn barrier(&mut self, lane: usize, op: &Op) -> Result<(), Error> {
        check(
            matches!(
                op,
                Op::Barrier {
                    kind: Barrier::Sync,
                    counted: false,
                    aligned
                } if *aligned || self.threads == 32
            ),
            "expected full CTA synchronization",
        )?;
        if self.threads == 32 && matches!(self.stage[lane], 2 | 4) {
            let round = self.stage[lane] / 2 - 1;
            let count = &mut self.grid_barriers[lane][round];
            check(*count < 2, "extra grid synchronization")?;
            *count += 1;
        } else {
            check(
                !self.synced[lane] && self.stage[lane] == 0,
                "expected one initialization barrier",
            )?;
            self.synced[lane] = true;
        }
        Ok(())
    }

    fn observe(
        &mut self,
        pc: Pc,
        lane: usize,
        op: &Op,
        types: [Type; 2],
        args: &[Value],
        result: Option<&Value>,
    ) -> Result<(), Error> {
        if !matches!(
            op,
            Op::Load(_) | Op::Store(_) | Op::AsyncCopy { .. } | Op::Atomic { .. }
        ) {
            return Ok(());
        }
        let (space, addr) = resolve_address(types[0], args[0].bits()?)?;
        let n = self.threads as u64;
        let value = || result.ok_or_else(|| error("missing split result"))?.bits();
        let increment = matches!(
            op,
            Op::Atomic {
                kind: Atomic::Add,
                memory: Memory {
                    order: Ordering::Release,
                    scope: Scope::Gpu
                },
                signed: false
            }
        );
        let poll = matches!(
            op,
            Op::Load(Memory {
                order: Ordering::Acquire,
                scope: Scope::Gpu
            })
        );
        if self.threads == 32 && (increment || poll) {
            // Keep both grid barriers. A single CTA needs exactly one
            // phase change and one successful acquire per round.
            let round = self.grid_events / 2;
            check(
                round < 2
                    && lane == 0
                    && self.stage[lane] == 2 * (round + 1)
                    && self.grid_barriers[lane][round] == 1
                    && space == Space::Global
                    && addr % 4 == 0
                    && *self.grid_address.get_or_insert(addr) == addr
                    && increment == self.grid_events.is_multiple_of(2)
                    && (!increment || (types[1] == Type::I32 && args[1].bits()? == 1 << 31))
                    && value()? == ((round ^ usize::from(poll)) as u64) << 31,
                "unexpected grid counter access",
            )?;
            self.grid_events += 1;
            return Ok(());
        }
        if matches!(op, Op::Atomic { .. }) {
            let stage = self.stage[lane];
            check(
                self.synced[lane]
                    && space == Space::Shared
                    && addr == 0
                    && self.sites.get(stage) == Some(&pc),
                "unexpected counter or phase",
            )?;
            let round = stage / 2;
            let old = value()?;
            if stage.is_multiple_of(2) {
                check(
                    self.init.iter().all(Option::is_some)
                        && args[1].bits()? == 2 * n - 1
                        && old == (round * self.threads + self.arrivals[round]) as u64,
                    "invalid split arrival",
                )?;
                self.arrivals[round] += 1;
            } else {
                check(args[1].bits()? == 0 && old < 2 * n, "invalid split poll")?;
                if old / n == round as u64 {
                    return Ok(());
                }
                check(self.arrivals[round] == self.threads, "early phase change")?;
            }
            self.stage[lane] += 1;
        } else if space == Space::Shared && addr < 8 {
            check(
                !self.other.contains(&(pc.block, pc.inst)),
                "variable barrier address",
            )?;
            match op {
                Op::Store(_)
                    if (addr == 0 || addr == 4) && !self.synced[lane] && types[1] == Type::I32 =>
                {
                    let slot = (addr / 4) as usize;
                    check(
                        args[1].bits()? == [0, n][slot] && *self.init[slot].get_or_insert(pc) == pc,
                        "invalid barrier initialization",
                    )?;
                }
                Op::Load(_) if self.synced[lane] && addr == 4 && value()? == n => {
                    self.loads.insert((pc.block, pc.inst));
                }
                _ => return Err(error("aliased split barrier storage")),
            }
        } else {
            self.other.insert((pc.block, pc.inst));
            check(
                !self.init.contains(&Some(pc)) && !self.loads.contains(&(pc.block, pc.inst)),
                "variable barrier address",
            )?;
        }
        Ok(())
    }
}

/// Audit a single tile or reduction warp and replace the split phases
/// with CTA synchronization. A partitioned tile also requires a full
/// rendezvous before the pipeline state can be destroyed. The returned kernel
/// is specific to these exact arguments and must pass differential execution.
///
/// # Errors
/// Rejects unsupported shapes, arithmetic uses of the counter, aliasing,
/// incomplete participation and polling without a completed phase.
pub fn collective_split(
    kernel: &Kernel,
    launch: Launch,
    params: &[u8],
    global: &mut [u8],
    constant: &[u8],
    mode: FloatMode,
) -> Result<Kernel, Error> {
    kernel.verify()?;
    if launch.block == [16, 18, 1] {
        return pipeline::specialize(kernel, launch, params, global, constant, mode);
    }
    let warp = launch.block == [32, 1, 1] && launch.dynamic_shared == 256;
    let tile = launch.block == [16, 16, 1] && launch.dynamic_shared == 0;
    check(
        launch.grid == [1; 3] && (warp || tile),
        "requires one full tile or one reduction warp",
    )?;
    let threads = if warp { 32 } else { 256 };
    let mut retries = 0;
    let mut increments = 0;
    let mut sites = vec![];
    let mut uses = BTreeMap::new();
    let mut next = 0;
    for (b, block) in kernel.blocks.iter().enumerate() {
        for d in block
            .args
            .iter()
            .chain(block.insts.iter().flat_map(|i| &i.results))
        {
            next = next.max(d.id.0);
        }
        for arg in block
            .insts
            .iter()
            .flat_map(|i| &i.args)
            .chain(block.term.edges().flat_map(|e| &e.args))
        {
            *uses.entry(*arg).or_insert(0usize) += 1;
        }
        for (i, inst) in block.insts.iter().enumerate() {
            if let Op::Atomic {
                kind,
                memory: Memory { scope, order },
                signed,
            } = inst.op
            {
                if warp
                    && !signed
                    && scope == Scope::Gpu
                    && kind == Atomic::Add
                    && order == Ordering::Release
                {
                    increments += 1;
                    continue;
                }
                // The reduction has an additional slow poll in each round.
                // Leave it unchanged. The dynamic audit rejects entry into
                // either slow path before the specialization can be used.
                if warp
                    && !signed
                    && scope == Scope::Cta
                    && kind == Atomic::Or
                    && order == Ordering::Acquire
                    && sites.len() == 2 * (retries + 1)
                {
                    retries += 1;
                    continue;
                }
                let expected = if sites.len() % 2 == 0 {
                    (Atomic::Inc, Ordering::Release)
                } else {
                    (Atomic::Or, Ordering::Acquire)
                };
                check(
                    !signed && scope == Scope::Cta && (kind, order) == expected,
                    "unexpected atomic protocol",
                )?;
                let cmp = block
                    .insts
                    .get(i + 1)
                    .ok_or_else(|| error("missing phase comparison"))?;
                check(
                    matches!(
                        cmp.op,
                        Op::Cmp {
                            kind: Cmp::Ge,
                            signed: false,
                            ftz: false
                        }
                    ) && cmp.args[0] == inst.results[0].id,
                    "expected phase comparison",
                )?;
                sites.push(Pc { block: b, inst: i });
            }
        }
    }
    check(
        !warp || (increments == 2 && retries == 2),
        "expected two grid increments and retry sites",
    )?;
    let mut audit = Audit {
        grid_barriers: vec![[0; 2]; threads],
        grid_address: None,
        grid_events: 0,
        threads,
        sites: sites
            .try_into()
            .map_err(|_| error("expected two arrival and poll pairs"))?,
        synced: vec![false; threads],
        stage: vec![0; threads],
        arrivals: [0; 2],
        init: [None; 2],
        loads: BTreeSet::new(),
        other: BTreeSet::new(),
    };
    execute(
        kernel,
        launch,
        params,
        global,
        constant,
        mode,
        Some(&mut audit),
    )?;
    check(
        audit.stage.iter().all(|&s| s == 4)
            && audit.loads.len() == 4
            && (!warp
                || (audit.grid_events == 4
                    && audit.grid_barriers.iter().all(|&counts| counts == [2, 2]))),
        "incomplete participation",
    )?;
    let mut out = kernel.clone();
    for &(b, i) in &audit.loads {
        let load = &mut out.blocks[b].insts[i];
        check(load.results[0].ty == Type::I32, "wrong counter width")?;
        load.op = Op::Const(threads as u64);
        load.args.clear();
    }
    // A counter value is used solely to test which half of [0,2N) it
    // occupies. At full participation the poll observes the opposite half.
    // Replace from the end so the recorded program counters remain stable.
    for (stage, pc) in audit.sites.iter().enumerate().rev() {
        let block = &mut out.blocks[pc.block];
        let count = block.insts[pc.inst + 1].args[1];
        check(
            audit.loads.iter().any(|&(b, i)| {
                b == pc.block && i < pc.inst && block.insts[i].results[0].id == count
            }) && uses.get(&block.insts[pc.inst].results[0].id) == Some(&1),
            "counter escapes phase test",
        )?;
        let op = &mut block.insts[pc.inst];
        op.op = Op::Const([0, threads as u64, threads as u64, 0][stage]);
        op.args.clear();
        if stage.is_multiple_of(2) {
            next = next
                .checked_add(1)
                .ok_or_else(|| error("no free barrier id"))?;
            block.insts.splice(pc.inst..pc.inst, cta_barrier(next));
        }
    }
    // Identical writes by the x=0 lanes initialized the same two words.
    // Once both rounds are collective there is no counter left to initialize.
    let [Some(counter), Some(count)] = audit.init else {
        return Err(error("missing barrier initialization"));
    };
    check(
        counter.block == count.block
            && counter.inst < count.inst
            && count.block < audit.sites[0].block,
        "expected two distinct initializers before first arrival",
    )?;
    for pc in [count, counter] {
        out.blocks[pc.block].insts.remove(pc.inst);
    }
    out.verify()?;
    Ok(out)
}
