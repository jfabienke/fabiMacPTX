// SPDX-License-Identifier: MIT OR Apache-2.0
//! Single-stage specialization of a partitioned CUDA pipeline. One warp
//! fills two 16x16 tiles. Eight warps wait for that warp, then consume them.
//! No stage is reused. Keep the original setup, copies, math and teardown.
use super::{
    Error, FloatMode, Launch, MemoryAudit, Pc, Value, check, error, execute, resolve_address,
};
use crate::ir::{
    Atomic, Barrier, BlockId, Cmp, CopySource, Def, Edge, Inst, Kernel, Op, Ordering, Scope, Space,
    Terminator, Type,
};

const CONSUMERS: usize = 256;
const LANES: usize = CONSUMERS + 32;

#[derive(Default)]
struct Lane {
    barriers: u8,
    ready: bool,
    transfers: usize,
    committed: bool,
    drained: bool,
    released: bool,
    stored: bool,
}

struct Audit {
    lanes: Vec<Lane>,
    sites: [Pc; 4],
    pointers: [u64; 3],
    arrivals: [usize; 2],
}

impl MemoryAudit for Audit {
    fn barrier(&mut self, lane: usize, op: &Op) -> Result<(), Error> {
        let state = &mut self.lanes[lane];
        check(
            state.barriers < 3
                && !state.ready
                && matches!(
                    op,
                    Op::Barrier {
                        kind: Barrier::Sync,
                        counted: false,
                        ..
                    }
                ),
            "unexpected pipeline initialization",
        )?;
        state.barriers += 1;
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
        let producer = lane >= CONSUMERS;
        let l = &mut self.lanes[lane];
        match op {
            Op::AsyncCommit => {
                check(
                    producer && l.transfers == 16 && !l.committed,
                    "incomplete pipeline copy",
                )?;
                l.committed = true;
                return Ok(());
            }
            Op::AsyncWait(Some(0)) => {
                check(l.committed && !l.drained, "unexpected pipeline wait")?;
                l.drained = true;
                return Ok(());
            }
            Op::AsyncWait(_) => return Err(error("expected a full pipeline drain")),
            Op::Load(_) | Op::Store(_) | Op::Atomic { .. } | Op::AsyncCopy { .. } => {}
            _ => return Ok(()),
        }
        let (space, addr) = resolve_address(types[0], args[0].bits()?)?;
        let i = l.transfers;
        if let Some(site) = self.sites.iter().position(|&s| s == pc) {
            let old = result
                .ok_or_else(|| error("missing pipeline result"))?
                .bits()?;
            let operand = args[1].bits()?;
            check(
                l.barriers == 3
                    && producer == (site < 2)
                    && !l.released
                    && space == Space::Shared
                    && addr == [8200, 8192, 8192, 8200][site],
                "unexpected pipeline role or counter",
            )?;
            if site.is_multiple_of(2) {
                check(!l.ready && operand == 0, "unexpected pipeline poll")?;
                if producer {
                    check(old == 0, "producer stage already in use")?;
                    l.ready = true;
                } else {
                    check(old == self.arrivals[0] as u64, "invalid pipeline phase")?;
                    l.ready = old == 32;
                }
            } else {
                let arrivals = &mut self.arrivals[site / 2];
                check(
                    l.ready
                        && if producer {
                            l.drained && operand == 63
                        } else {
                            i == 32 && operand == 511
                        }
                        && old == *arrivals as u64,
                    "invalid pipeline release",
                )?;
                *arrivals += 1;
                l.released = true;
            }
            return Ok(());
        }
        match (space, op) {
            (Space::Param, Op::Load(_)) => {}
            (
                Space::Shared,
                Op::AsyncCopy {
                    bytes: 4,
                    source: CopySource::Size,
                },
            ) => {
                check(
                    producer && l.ready && !l.committed && i < 16 && args[2].bits()? == 4,
                    "invalid pipeline copy",
                )?;
                let word = (lane - CONSUMERS + 32 * (i / 2)) as u64;
                let array = i % 2;
                check(
                    addr == 4096 * array as u64 + 4 * word
                        && resolve_address(types[1], args[1].bits()?)?
                            == (Space::Global, self.pointers[1 + array] + 4 * word),
                    "wrong producer tile address",
                )?;
                l.transfers += 1;
            }
            (Space::Shared, Op::Load(_)) if addr < 8192 => {
                let k = i / 2;
                let offset = if i.is_multiple_of(2) {
                    4096 + 4 * (16 * k + lane % 16)
                } else {
                    4 * (lane / 16 * 16 + k)
                };
                check(
                    !producer && l.ready && !l.released && i < 32 && addr == offset as u64,
                    "wrong consumer tile read",
                )?;
                l.transfers += 1;
            }
            (Space::Global, Op::Store(_)) => {
                check(
                    !producer
                        && l.released
                        && !l.stored
                        && types[1] == Type::Scalar(crate::ir::Scalar::F32)
                        && addr == self.pointers[0] + 4 * lane as u64,
                    "wrong pipeline output",
                )?;
                l.stored = true;
            }
            // Only the eight barrier records and the lifetime reference count
            // may be touched by setup and teardown. No other observer of the
            // elided arrival words is allowed during the computation.
            (Space::Shared, Op::Load(_)) if matches!(addr, 8196 | 8204 | 8256) => {}
            (Space::Shared, Op::Store(_))
                if (8192..=8256).contains(&addr)
                    && types[1] == Type::I32
                    && (l.barriers < 3 || l.released) => {}
            (
                Space::Shared,
                Op::Atomic {
                    kind: Atomic::Add, ..
                },
            ) if addr == 8256 => {}
            _ => return Err(error("unexpected pipeline memory operation")),
        }
        Ok(())
    }
}

fn sites(k: &Kernel) -> Result<[Pc; 4], Error> {
    let mut sites = vec![];
    for (b, block) in k.blocks.iter().enumerate() {
        for (i, inst) in block.insts.iter().enumerate() {
            let Op::Atomic {
                kind,
                signed,
                memory,
            } = inst.op
            else {
                continue;
            };
            if kind == Atomic::Add {
                continue;
            }
            let expected = if sites.len() % 2 == 0 {
                (Atomic::Or, Ordering::Acquire)
            } else {
                (Atomic::Inc, Ordering::Release)
            };
            check(
                !signed
                    && memory.scope == Scope::Cta
                    && (kind, memory.order) == expected
                    && inst.results[0].ty == Type::I32,
                "unexpected pipeline atomic",
            )?;
            let id = inst.results[0].id;
            let cmp = block
                .insts
                .get(i + 1)
                .ok_or_else(|| error("missing pipeline test"))?;
            check(
                matches!(
                    cmp.op,
                    Op::Cmp {
                        kind: Cmp::Ge,
                        signed: false,
                        ftz: false
                    }
                ) && cmp.args[0] == id
                    && block
                        .insts
                        .iter()
                        .flat_map(|x| &x.args)
                        .filter(|&&a| a == id)
                        .count()
                        == 1
                    && !block.term.edges().any(|e| e.args.contains(&id)),
                "pipeline counter escapes phase comparison",
            )?;
            sites.push(Pc { block: b, inst: i });
        }
    }
    sites
        .try_into()
        .map_err(|_| error("expected producer and consumer phase pairs"))
}

// Split the role diamond into two diamonds around a common CTA barrier.
// Move the forwarding block after the producer region to avoid creating
// a backwards edge. The two arms pass the same typed iteration state.
fn rendezvous(k: &mut Kernel, sites: [Pc; 4]) -> Result<(), Error> {
    let blocks = &mut k.blocks;
    let fork = blocks[..sites[0].block]
        .iter()
        .rposition(|b| {
            matches!(
                b.insts.as_slice(),
                [
                    Inst {
                        op: Op::Const(15),
                        ..
                    },
                    Inst {
                        op: Op::Cmp {
                            kind: Cmp::Gt,
                            signed: false,
                            ftz: false
                        },
                        ..
                    }
                ]
            )
        })
        .ok_or_else(|| error("missing pipeline role selection"))?;
    let skip = fork + 1;
    let Terminator::Cond { pred, yes, no } = &blocks[fork].term else {
        return Err(error("missing role branch"));
    };
    let test = &blocks[fork].insts[1];
    let row = no
        .args
        .iter()
        .position(|&a| a == test.args[0])
        .ok_or_else(|| error("missing pipeline row"))?;
    check(
        *pred == test.results[0].id
            && test.args[1] == blocks[fork].insts[0].results[0].id
            && yes.target.0 == skip + 1
            && no.target.0 == skip
            && yes.args == no.args
            && blocks[skip].insts.is_empty(),
        "unexpected pipeline diamond",
    )?;
    let Terminator::Branch(consume) = blocks[skip].term.clone() else {
        return Err(error("expected role forwarding"));
    };
    let first = consume.target.0;
    let join = sites[3].block + 1;
    check(
        skip < sites[0].block
            && sites[0].block < sites[1].block
            && sites[1].block < first
            && first <= sites[2].block
            && sites[2].block < sites[3].block
            && join < blocks.len()
            && consume
                .args
                .iter()
                .copied()
                .eq(blocks[skip].args.iter().map(|d| d.id)),
        "unexpected pipeline regions",
    )?;
    let mut exits = 0;
    for block in &mut blocks[skip + 1..first] {
        if let Terminator::Cond { yes, .. } = &mut block.term
            && yes.target.0 == join
        {
            yes.target = BlockId(skip);
            exits += 1;
        }
    }
    check(exits == 2, "unexpected producer exits")?;
    let next = blocks
        .iter()
        .flat_map(|b| b.args.iter().chain(b.insts.iter().flat_map(|i| &i.results)))
        .map(|d| d.id.0)
        .max()
        .unwrap_or(0);
    check(next <= u32::MAX - 4, "no free pipeline ids")?;

    let limit = Def::new(next + 2, Type::I32);
    let role = Def::new(next + 3, Type::PRED);
    let cmp = blocks[fork].insts[1].op.clone();
    let b = &mut blocks[skip];
    b.insts.extend(super::cta_barrier(next + 1));
    b.insts.extend([
        Inst {
            op: Op::Const(15),
            args: vec![],
            results: vec![limit],
        },
        Inst {
            op: cmp,
            args: vec![b.args[row].id, limit.id],
            results: vec![role],
        },
    ]);
    b.term = Terminator::Cond {
        pred: role.id,
        yes: Edge {
            target: BlockId(join),
            args: consume.args.clone(),
        },
        no: consume,
    };
    // No warp may invalidate a stage record while another warp still
    // reads its count, even if the derived phase bit is no longer live.
    blocks[join].insts.splice(..0, super::cta_barrier(next + 4));
    blocks[skip..first].rotate_left(1);
    let adjust = |edge: &mut Edge| {
        if edge.target.0 == skip {
            edge.target.0 = first - 1
        } else if (skip + 1..first).contains(&edge.target.0) {
            edge.target.0 -= 1
        }
    };
    for block in blocks {
        match &mut block.term {
            Terminator::Branch(edge) => adjust(edge),
            Terminator::Cond { yes, no, .. } => {
                adjust(yes);
                adjust(no);
            }
            _ => {}
        }
    }
    Ok(())
}

pub(super) fn specialize(
    kernel: &Kernel,
    launch: Launch,
    params: &[u8],
    global: &mut [u8],
    constant: &[u8],
    mode: FloatMode,
) -> Result<Kernel, Error> {
    check(
        launch.grid == [1; 3]
            && launch.dynamic_shared == 0
            && kernel.layout.shared == 8264
            && params.len() == 32
            && params[24..] == [16, 0, 0, 0, 16, 0, 0, 0],
        "expected a single 16x16 pipeline tile",
    )?;
    let mut pointers = [0; 3];
    for (p, &bytes) in pointers.iter_mut().zip(params.as_chunks::<8>().0) {
        *p = u64::from_le_bytes(bytes);
        check(
            *p % 4 == 0
                && p.checked_add(1024)
                    .is_some_and(|end| end <= global.len() as u64),
            "invalid tile extent",
        )?;
    }
    check(
        pointers[1..]
            .iter()
            .all(|p| p.abs_diff(pointers[0]) >= 1024),
        "overlapping pipeline output",
    )?;
    let sites = sites(kernel)?;
    let mut audit = Audit {
        lanes: (0..LANES).map(|_| Lane::default()).collect(),
        sites,
        pointers,
        arrivals: [0; 2],
    };
    let mut original = global.to_vec();
    execute(
        kernel,
        launch,
        params,
        &mut original,
        constant,
        mode,
        Some(&mut audit),
    )?;
    check(
        audit.arrivals == [32, 256]
            && audit
                .lanes
                .iter()
                .enumerate()
                .all(|(lane, l)| l.barriers == 3 && l.released && l.stored == (lane < CONSUMERS)),
        "incomplete pipeline participation",
    )?;
    let mut out = kernel.clone();
    for (pc, old) in sites.into_iter().zip([0, 0, 32, 0]) {
        let inst = &mut out.blocks[pc.block].insts[pc.inst];
        inst.op = Op::Const(old);
        inst.args.clear();
    }
    rendezvous(&mut out, sites)?;
    out.verify()?;
    execute(&out, launch, params, global, constant, mode, None)?;
    check(global == original, "pipeline specialization changed output")?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::{Pc, rendezvous};
    use crate::ir::{Module, Op, Terminator};

    // A reduced role diamond. Both producer exits carry the row as an SSA
    // argument. The consumer must receive the same row after reconvergence.
    const ROLES: &str = r#"kir 1
kernel roles 0 0 0
block ^0
  %0:i32 = special tid.y
  br ^1 %0
block ^1 %1:i32
  %2:i32 = const 0xf
  %3:pred = cmp gt false false %1 %2
  cond %3 ^3 %1 | ^2 %1
block ^2 %4:i32
  br ^5 %4
block ^3 %5:i32
  %6:i32 = const 0x10
  %7:pred = cmp eq false false %5 %6
  cond %7 ^7 %5 | ^4 %5
block ^4 %8:i32
  %9:i32 = const 0x11
  %10:pred = cmp eq false false %8 %9
  cond %10 ^7 %8 | ^4 %8
block ^5 %11:i32
  br ^6 %11
block ^6 %12:i32
  br ^7 %12
block ^7 %13:i32
  ret
end
"#;

    #[test]
    fn both_roles_meet_before_consumption_and_before_teardown() {
        let module = ROLES.parse::<Module>().expect("role diamond");
        let mut kernel = module.kernels[0].clone();
        let sites = [3, 4, 5, 6].map(|block| Pc { block, inst: 0 });
        rendezvous(&mut kernel, sites).expect("two producer exits");
        kernel.verify().expect("valid SSA");
        for (i, b) in kernel.blocks.iter().enumerate() {
            assert_eq!(
                b.insts.iter().any(|op| matches!(op.op, Op::Barrier { .. })),
                matches!(i, 4 | 7)
            );
        }
        for i in [2, 3] {
            let Terminator::Cond { yes, .. } = &kernel.blocks[i].term else {
                panic!("producer exit")
            };
            assert_eq!(yes.target.0, 4);
        }
        let Terminator::Cond { yes, no, .. } = &kernel.blocks[4].term else {
            panic!("role selection")
        };
        assert_eq!((yes.target.0, no.target.0), (7, 5));
        assert_eq!(yes.args, no.args);
        let mut malformed = module.kernels[0].clone();
        malformed.blocks[4].term = Terminator::Return;
        assert!(rendezvous(&mut malformed, sites).is_err());
    }
}
