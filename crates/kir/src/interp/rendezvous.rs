// SPDX-License-Identifier: MIT OR Apache-2.0
//! Launch-specific lowering of a cooperative groups warp rendezvous.
//! Validate the original execution, including the elected warp and its
//! partials, before specializing that exact launch for a lockstep backend.
use super::{Error, FloatMode, Launch, Pc, Value, WARP, error, execute, resolve_address};
use crate::ir::{
    Alu, Atomic, Barrier, BlockId, Def, Float, Inst, Kernel, Memory, Op, Ordering,
    RESERVED_SHARED_1, Scope, Shuffle, Space, Terminator, Type,
};
use std::collections::HashMap;

fn check(ok: bool, reason: &str) -> Result<(), Error> {
    if ok {
        Ok(())
    } else {
        Err(error(format!("warp rendezvous: {reason}")))
    }
}

pub(super) struct Audit {
    arrival: usize,
    warps: usize,
    cleared: u32,
    arrived: u32,
    released: u32,
    partials: Vec<Option<u64>>,
    writers: Vec<u32>,
    readers: u32,
    results: u32,
    polls: Vec<bool>,
}

impl super::MemoryAudit for Audit {
    fn observe(
        &mut self,
        pc: Pc,
        lane: usize,
        op: &Op,
        types: [Type; 2],
        args: &[Value],
        result: Option<&Value>,
    ) -> Result<(), Error> {
        if !matches!(op, Op::Load(_) | Op::Store(_) | Op::Atomic { .. }) {
            return Ok(());
        }
        let (space, addr) = resolve_address(types[0], args[0].bits()?)?;
        let warp = lane / WARP;
        let bit = 1u32 << warp;
        let width = self.warps / 2;
        let leader = warp % width == width - 1;
        let tile = warp / width;
        let field = ((1u32 << width) - 1) << (tile * width);
        let base = RESERVED_SHARED_1 as u64;
        let a = self.arrival;
        let flag = space == Space::Shared && addr == base + 4 * u64::from(width.ilog2() - 1);
        match op {
            Op::Atomic {
                kind: Atomic::And, ..
            } if pc.block < a => {
                check(
                    flag && lane.is_multiple_of(WARP)
                        && self.cleared & bit == 0
                        && args[1].bits()? == u64::from(!bit),
                    "invalid initial clear",
                )?;
                self.cleared |= bit;
            }
            Op::Atomic {
                kind: Atomic::Or, ..
            } => {
                check(
                    flag && lane.is_multiple_of(WARP)
                        && self.cleared & bit != 0
                        && self.writers[warp] == u32::MAX
                        && args[1].bits()? == u64::from(bit)
                        && self.arrived == bit - 1
                        && result.and_then(|v| v.bits().ok()) == Some(u64::from(bit - 1)),
                    "arrival is not ordered or has the wrong mask",
                )?;
                self.arrived |= bit;
            }
            Op::Atomic {
                kind: Atomic::And, ..
            } => {
                check(
                    flag && leader
                        && lane.is_multiple_of(WARP)
                        && self.released & field == 0
                        && self.results & field == field
                        && args[1].bits()? == u64::from(!field),
                    "invalid release",
                )?;
                self.released |= field;
            }
            Op::Load(Memory {
                order: Ordering::Acquire,
                ..
            }) => {
                check(
                    flag && !leader && self.arrived & bit != 0,
                    "unexpected poll",
                )?;
                self.polls[lane] = true;
            }
            Op::Store(_) if pc.block == a - 1 => {
                let value = args[1].bits()?;
                let lane_bit = 1 << (lane % WARP);
                check(
                    space == Space::Shared
                        && addr == base + 32 + 8 * warp as u64
                        && self.writers[warp] & lane_bit == 0
                        && *self.partials[warp].get_or_insert(value) == value,
                    "nonuniform warp partial",
                )?;
                self.writers[warp] |= lane_bit;
            }
            Op::Load(_) | Op::Store(_) if pc.block == a + 4 => {
                let j = lane % WARP;
                let slot = tile * width + j;
                check(
                    leader
                        && j < width
                        && self.arrived & field == field
                        && space == Space::Shared
                        && addr == base + 32 + 8 * slot as u64,
                    "invalid elected warp access",
                )?;
                let slot_bit = 1 << slot;
                if matches!(op, Op::Load(_)) {
                    check(self.readers & slot_bit == 0, "repeated partial read")?;
                    self.readers |= slot_bit;
                } else {
                    check(
                        self.readers & field == field && self.results & slot_bit == 0,
                        "premature result",
                    )?;
                    self.results |= slot_bit;
                }
            }
            Op::Load(_) if pc.block == a + 10 => {
                check(
                    space == Space::Shared
                        && addr == base + 32 + 8 * warp as u64
                        && self.released & field == field
                        && lane.is_multiple_of(width * WARP),
                    "invalid subtotal read",
                )?;
            }
            _ => check(
                space != Space::Shared || addr <= base - 32,
                "aliased rendezvous scratch",
            )?,
        }
        Ok(())
    }
}

/// Compile an ordered, two-tile rendezvous for one fixed set of arguments.
/// Executes the original kernel in `global` to check the contract. The caller
/// must use the exact same launch, inputs and arithmetic policy, and compare
/// execution of the returned kernel against the original before dispatch.
///
/// # Errors
/// Returns an error on an unsupported handshake, ownership or execution trace.
pub fn ordered_rendezvous(
    kernel: &Kernel,
    launch: Launch,
    params: &[u8],
    global: &mut [u8],
    constant: &[u8],
    mode: FloatMode,
) -> Result<Kernel, Error> {
    kernel.verify()?;
    let [threads, y, z] = launch.block;
    check(
        launch.grid == [1; 3]
            && y == 1
            && z == 1
            && matches!(threads, 128 | 256 | 512 | 1024)
            && kernel.uses_reserved_shared(),
        "requires one block with two full multi-warp tiles",
    )?;
    let warps = threads as usize / WARP;
    let (init, a, next) = protocol(kernel)?;
    let mut audit = Audit {
        arrival: a,
        warps,
        cleared: 0,
        arrived: 0,
        released: 0,
        partials: vec![None; warps],
        writers: vec![0; warps],
        readers: 0,
        results: 0,
        polls: vec![false; threads as usize],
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
        audit.released.count_ones() == warps as u32
            && audit.polls.iter().filter(|&&b| b).count() == (warps - 2) * WARP,
        "incomplete rendezvous",
    )?;

    lower(kernel, init, a, next)
}

fn protocol(kernel: &Kernel) -> Result<(usize, usize, u32), Error> {
    let mut atomic = Vec::new();
    let mut sync = Vec::new();
    let mut polls = Vec::new();
    let mut next = 0;
    for (b, block) in kernel.blocks.iter().enumerate() {
        for d in block
            .args
            .iter()
            .chain(block.insts.iter().flat_map(|i| &i.results))
        {
            next = next.max(d.id.0);
        }
        for inst in &block.insts {
            match inst.op {
                Op::Atomic {
                    kind,
                    signed: false,
                    memory:
                        Memory {
                            scope: Scope::Cta,
                            order,
                        },
                } => atomic.push((b, kind, order)),
                Op::Load(Memory {
                    scope: Scope::Cta,
                    order: Ordering::Acquire,
                }) => polls.push(b),
                Op::Barrier {
                    kind: Barrier::Sync,
                    counted: false,
                    ..
                } => sync.push(b),
                Op::Atomic { .. } | Op::Barrier { .. } | Op::AsyncCopy { .. } | Op::Matrix(..) => {
                    return Err(error("unexpected collective operation"));
                }
                _ => {}
            }
        }
    }
    let [
        (init, Atomic::And, Ordering::Release),
        (a, Atomic::Or, Ordering::AcqRel),
        (release, Atomic::And, Ordering::Release),
    ] = atomic.as_slice()
    else {
        return Err(error("expected a single AND/OR/AND rendezvous"));
    };
    let a = *a;
    // Relative to arrival a, the broadcast is a+1, the winning arm
    // a+3..=a+6, the wait a+7..=a+8, and the common join a+9.
    let blocks = &kernel.blocks;
    check(
        a >= 2
            && blocks.len() > a + 11
            && *init + 1 < a
            && *release == a + 6
            && sync == [*init + 1, a + 11]
            && polls == [a + 7]
            && next < u32::MAX - 5,
        "unexpected control flow",
    )?;
    let branch =
        |b: usize, x: usize| matches!(&blocks[b].term, Terminator::Branch(e) if e.target.0 == x);
    let split = |b: usize, x: usize, y: usize| {
        matches!(&blocks[b].term, Terminator::Cond { yes, no, .. }
                 if yes.target.0 == x && no.target.0 == y)
    };
    check(
        split(a - 1, a + 1, a)
            && branch(a, a + 1)
            && split(a + 1, a + 3, a + 2)
            && branch(a + 2, a + 7)
            && split(a + 3, a + 5, a + 4)
            && branch(a + 4, a + 5)
            && split(a + 5, a + 9, a + 6)
            && branch(a + 6, a + 9)
            && split(a + 7, a + 9, a + 8)
            && branch(a + 8, a + 7)
            && blocks[a + 8].insts.is_empty()
            && split(a + 9, a + 11, a + 10)
            && branch(a + 10, a + 11),
        "unexpected election diamond",
    )?;
    let ops = |b: usize| blocks[b].insts.iter().map(|i| &i.op).collect::<Vec<_>>();
    let broadcast = ops(a + 1);
    let broadcast = broadcast
        .strip_prefix(&[&Op::Const(31)])
        .unwrap_or(&broadcast);
    check(
        matches!(
            broadcast,
            [
                Op::Shuffle(Shuffle::Idx),
                Op::Alu { kind: Alu::Or, .. },
                Op::Alu { kind: Alu::And, .. },
                Op::Cmp {
                    kind: crate::ir::Cmp::Eq,
                    ..
                }
            ]
        ) && matches!(
            ops(a + 7).as_slice(),
            [
                Op::Address,
                Op::Load(_),
                Op::Alu { kind: Alu::And, .. },
                Op::Const(0),
                Op::Cmp {
                    kind: crate::ir::Cmp::Eq,
                    ..
                }
            ]
        ),
        "unexpected broadcast or wait",
    )?;
    check(
        blocks[a - 1]
            .insts
            .iter()
            .filter(|i| matches!(i.op, Op::Store(_)))
            .count()
            == 1
            && matches!(
                ops(a).as_slice(),
                [
                    Op::Address,
                    Op::Atomic {
                        kind: Atomic::Or,
                        ..
                    }
                ]
            ),
        "unexpected publication",
    )?;
    Ok((*init, a, next))
}

fn lower(kernel: &Kernel, init: usize, a: usize, mut next: u32) -> Result<Kernel, Error> {
    let mut out = kernel.clone();
    let blocks = &mut out.blocks;
    // Publish only lane zero's bit-identical copy of each partial.
    let stores = &mut blocks[a - 1].insts;
    let pos = stores
        .iter()
        .position(|i| matches!(i.op, Op::Store(_)))
        .ok_or_else(|| error("missing partial"))?;
    let mut partial = stores.remove(pos);
    let mut fresh = |ty| {
        next += 1;
        Def::new(next, ty)
    };
    let mut types = HashMap::new();
    for d in blocks[a - 1]
        .args
        .iter()
        .chain(blocks[a - 1].insts.iter().flat_map(|i| &i.results))
    {
        types.insert(d.id, d.ty);
    }
    for id in &mut partial.args {
        let def = fresh(
            *types
                .get(id)
                .ok_or_else(|| error("expected local partial operand"))?,
        );
        if let Terminator::Cond { no, .. } = &mut blocks[a - 1].term {
            no.args.push(*id);
        }
        blocks[a].args.push(def);
        *id = def.id;
    }
    // A one-hot arrival at position k sees precisely the lower k bits.
    let arrival = blocks[a]
        .insts
        .pop()
        .ok_or_else(|| error("missing arrival"))?;
    check(
        matches!(
            arrival.op,
            Op::Atomic {
                kind: Atomic::Or,
                ..
            }
        ),
        "expected terminal arrival",
    )?;
    let one = fresh(Type::I32);
    blocks[a].insts.extend([
        partial,
        Inst {
            op: Op::Const(1),
            args: vec![],
            results: vec![one],
        },
        Inst {
            op: Op::Alu {
                kind: Alu::Sub,
                signed: false,
                signed_rhs: false,
                float: Float::default(),
            },
            args: vec![arrival.args[1], one.id],
            results: arrival.results,
        },
    ]);
    for b in [init, a + 6] {
        blocks[b]
            .insts
            .retain(|i| !matches!(i.op, Op::Atomic { .. }));
    }
    // All warps publish before either tile consumes. All warps wait for
    // both elected warps to finish before they can read either result.
    for b in [a + 1, a + 9] {
        let id = fresh(Type::I32);
        blocks[b].insts.splice(
            ..0,
            [
                Inst {
                    op: Op::Const(0),
                    args: vec![],
                    results: vec![id],
                },
                Inst {
                    op: Op::Barrier {
                        kind: Barrier::Sync,
                        counted: false,
                        aligned: false,
                    },
                    args: vec![id.id],
                    results: vec![],
                },
            ],
        );
    }
    let Terminator::Cond { yes, .. } = &blocks[a + 7].term else {
        return Err(error("missing poll exit"));
    };
    let exit = yes.clone();
    blocks[a + 7].insts.clear();
    blocks[a + 7].term = Terminator::Branch(exit);
    blocks.remove(a + 8);
    for block in blocks {
        let adjust = |id: &mut BlockId| -> Result<(), Error> {
            check(id.0 != a + 8, "branch to removed poll latch")?;
            if id.0 > a + 8 {
                id.0 -= 1;
            }
            Ok(())
        };
        match &mut block.term {
            Terminator::Branch(e) => adjust(&mut e.target)?,
            Terminator::Cond { yes, no, .. } => {
                adjust(&mut yes.target)?;
                adjust(&mut no.target)?;
            }
            _ => {}
        }
    }
    out.verify()?;
    Ok(out)
}
