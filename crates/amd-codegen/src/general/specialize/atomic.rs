// SPDX-License-Identifier: MIT OR Apache-2.0
//! Combine final relaxed additions only when the old value cannot escape.
//! Grouping is by allocation and address, never by the input payload.
use super::{Alu, Cell, Data, Global, Inst, Kernel, Num, Result, Scalar, State, Terminator, Type};
use std::collections::BTreeMap;

fn terminal(k: &Kernel, inst: &Inst) -> bool {
    k.blocks.iter().any(|b| {
        b.insts.last().is_some_and(|last| std::ptr::eq(inst, last))
            && match &b.term {
                Terminator::Return => true,
                Terminator::Branch(e) if e.args.is_empty() => {
                    let dst = &k.blocks[e.target.0];
                    dst.insts.is_empty() && matches!(dst.term, Terminator::Return)
                }
                _ => false,
            }
    })
}
impl State<'_> {
    /// With exclusive host ownership, per-byte grid access checks can
    /// prove that only one lane ever observes or modifies this word.
    pub(super) fn isolated_rmw(
        &mut self,
        lanes: &[usize],
        args: &[Vec<Cell>],
        op: kir::ir::Atomic,
        signed: bool,
    ) -> Result<Cell> {
        use super::{Cmp, Kind};
        use kir::ir::Atomic;
        let old = self.global(lanes, &args[0], None, 1)?;
        let x = self.word(lanes, &vec![old; lanes.len()], false)?;
        let y = self.word(lanes, &args[1], false)?;
        let r = match op {
            Atomic::Exch => y,
            Atomic::Add => self.alu(Alu::Add, x, y),
            Atomic::And => self.alu(Alu::And, x, y),
            Atomic::Or => self.alu(Alu::Or, x, y),
            Atomic::Xor => self.alu(Alu::Xor, x, y),
            Atomic::Cas => {
                let swap = self.word(lanes, &args[2], false)?;
                let equal = self.cmp(Cmp::Eq, x, y);
                self.select(equal, swap, x)
            }
            Atomic::Min | Atomic::Max => {
                let cmp = if op == Atomic::Max { Cmp::Gt } else { Cmp::Lt };
                let keep = self.b.push(Kind::Compare(cmp, signed), &[x, y]);
                self.select(keep, x, y)
            }
            Atomic::Inc | Atomic::Dec => {
                let zero = self.imm(0);
                let one = self.imm(1);
                if op == Atomic::Inc {
                    let reset = self.cmp(Cmp::Ge, x, y);
                    let inc = self.alu(Alu::Add, x, one);
                    self.select(reset, zero, inc)
                } else {
                    let empty = self.cmp(Cmp::Eq, x, zero);
                    let over = self.cmp(Cmp::Gt, x, y);
                    let reset = self.alu(Alu::Or, empty, over);
                    let dec = self.alu(Alu::Sub, x, one);
                    self.select(reset, y, dec)
                }
            }
        };
        self.global(lanes, &args[0], Some(&vec![Data(r, None); lanes.len()]), 1)?;
        self.b.exclusive = true;
        Ok(old)
    }

    pub(super) fn combine_final_add(
        &mut self,
        k: &Kernel,
        inst: &Inst,
        t: Type,
        lanes: &[usize],
        args: &[Vec<Cell>],
    ) -> Result<bool> {
        if self.condition.is_some() || !terminal(k, inst) {
            return Ok(false);
        }
        let mut bins = BTreeMap::<(u8, u64), Vec<usize>>::new();
        for (i, &p) in args[0].iter().enumerate() {
            let Global(s, offset) = p else {
                return Ok(false);
            };
            bins.entry((s, offset)).or_default().push(i);
        }
        if bins.len() == lanes.len() {
            return Ok(false);
        }
        let Global(s, _) = args[0][0] else {
            return Ok(false);
        };
        if self.access.keys().any(|&(reg, _, _)| reg == s) || bins.keys().any(|&(reg, _)| reg != s)
        {
            return Err("unsupported shared atomic destination".into());
        }
        let leaders = bins.values().map(|pos| lanes[pos[0]]).collect::<Vec<_>>();
        let ptr = bins.values().map(|pos| args[0][pos[0]]).collect::<Vec<_>>();
        let old = self.global(&leaders, &ptr, None, 1)?;
        let result = if t == Type::I32 && args[1].iter().all(|v| matches!(v, Num(_))) {
            // Modular integer sums commute. Elect one writer per bin even
            // when the original addends span multiple workgroups.
            let deltas = bins
                .values()
                .map(|indices| {
                    let mut n = 0u32;
                    for &j in indices {
                        n = n.wrapping_add(args[1][j].number()? as u32);
                    }
                    Ok(Num(u64::from(n)))
                })
                .collect::<Result<Vec<_>>>()?;
            self.dynamic_alu(
                &leaders,
                &[vec![old; leaders.len()], deltas],
                Alu::Add,
                t,
                false,
            )?
        } else if t == Type::Scalar(Scalar::F32)
            && bins.len() == 1
            && self.count <= 64
            && self.spec.groups() == 1
        {
            // Preserve KIR lane order including the initial value. All
            // source lanes are still live when each bpermute executes.
            let mut r = old;
            for (&lane, &v) in lanes.iter().zip(&args[1]) {
                let x = self.exchange(&leaders, &[lane], &[v])?;
                r = self.dynamic_alu(
                    &leaders,
                    &[vec![r], vec![Data(x, None)]],
                    Alu::Add,
                    t,
                    false,
                )?;
            }
            r
        } else {
            return Err("unsupported contended atomic add".into());
        };
        self.global(&leaders, &ptr, Some(&vec![result; leaders.len()]), 1)?;
        self.final_bins.insert(s);
        Ok(true)
    }
}

// Unsigned upper bound and guaranteed trailing zero bits. Unknown inputs
// have the full u32 range. Reject wraparound instead of narrowing a proof.
#[derive(Clone, Copy)]
pub(super) struct Range(u32, u32);

impl State<'_> {
    fn range(&self, values: &[Cell]) -> Range {
        let mut max = 0;
        let mut zeros = 32;
        for v in values {
            let Range(n, z) = match *v {
                Num(k) => Range(k as u32, (k as u32).trailing_zeros()),
                Data(r, None) => self.ranges.get(&r).copied().unwrap_or(Range(u32::MAX, 0)),
                _ => return Range(u32::MAX, 0),
            };
            max = max.max(n);
            zeros = zeros.min(z);
        }
        Range(max, zeros)
    }

    pub(super) fn note_range(&mut self, out: Cell, op: Alu, signed: bool, args: &[Vec<Cell>]) {
        let Data(r, None) = out else { return };
        if !matches!(op, Alu::And | Alu::Add | Alu::Shl | Alu::Shr) {
            return;
        }
        let Range(x, a) = self.range(&args[0]);
        let Range(y, b) = self.range(&args[1]);
        let bound = match op {
            Alu::And => Range(x.min(y), a.max(b)),
            Alu::Add => Range(x.saturating_add(y), a.min(b)),
            Alu::Shl | Alu::Shr if y < 32 && args[1].iter().all(|v| *v == Num(u64::from(y))) => {
                if op == Alu::Shl {
                    Range(
                        u32::try_from(u64::from(x) << y).unwrap_or(u32::MAX),
                        (a + y).min(32),
                    )
                } else if !signed {
                    Range(x >> y, a.saturating_sub(y))
                } else {
                    return;
                }
            }
            _ => return,
        };
        self.ranges.insert(r, bound);
    }

    pub(super) fn shared_add(&mut self, lanes: &[usize], args: &[Vec<Cell>]) -> Result<Cell> {
        if self.spec.serial || !self.direct || !self.pending_words.is_empty() {
            return Err("requires isolated LDS atomic phase".into());
        }
        let elected =
            self.condition.is_some() && self.spec.groups() == 1 && self.width.is_multiple_of(32);
        if elected || self.access.keys().any(|&(s, _, _)| s == 0) {
            self.b.audit_lds = true;
        }
        let Range(max, zeros) = self.range(&args[0]);
        if zeros < 2 || u64::from(max) + 4 > self.spec.shared as u64 {
            return Err("cannot prove shared atomic address".into());
        }
        // All accesses until the next complete CTA barrier must be atomic.
        // Conservatively forget prior byte values and zero LDS at entry.
        if !self.atomic_phase {
            self.shared.clear();
            self.atomic_phase = true;
            self.b.zero_lds = self.spec.shared;
        }
        let addr = self.word(lanes, &args[0], false)?;
        let value = self.word(lanes, &args[1], false)?;
        let mut inputs = vec![addr, value];
        inputs.extend(self.mem_predicate(lanes)?);
        let r = self.b.push(super::Kind::SharedAdd, &inputs);
        Ok(if elected {
            Data(r, None)
        } else {
            Cell::Missing
        })
    }
}

impl State<'_> {
    // All participating lanes target one isolated location. For an unused
    // integer atomic result only the count matters. Identical byte stores
    // have the same final value whenever any participant writes.
    pub(super) fn merge_conditional(
        &mut self,
        k: &Kernel,
        i: &Inst,
        lanes: &[usize],
        args: &[Vec<Cell>],
    ) -> Result<bool> {
        use super::{Cmp, Kind, Memory};
        let add = match i.op {
            super::Op::Atomic {
                kind: kir::ir::Atomic::Add,
                memory,
                ..
            } if memory == Memory::default() && i.results[0].ty == Type::I32 => true,
            super::Op::Store(m)
                if m == Memory::default() && self.types[&i.args[1]] == Type::Scalar(Scalar::I8) =>
            {
                false
            }
            _ => return Ok(false),
        };
        if self.condition.is_none()
            || self.fault.is_some()
            || !terminal(k, i)
            || lanes.len() < 2
            || !args[0].iter().all(|v| *v == args[0][0])
            || !args[1].iter().all(|v| *v == args[1][0])
        {
            return Ok(false);
        }
        let (Global(slot, _), Num(value)) = (args[0][0], args[1][0]) else {
            return Ok(false);
        };
        if self.access.keys().any(|&(reg, _, _)| reg == slot) {
            return Err("terminal vote aliases an earlier access".into());
        }
        let active = self
            .mem_predicate(lanes)?
            .ok_or("missing conditional mask")?;
        let bits = self.b.push(Kind::Ballot, &[active]);
        let local = self.bit_count(Alu::Popc, bits, false);
        // Read the second warp's count from lane 32 via barriered LDS.
        let upper = self.imm(32);
        let second = self.b.push(Kind::Exchange, &[upper, local]);
        let count = self.alu(Alu::Add, local, second);
        let zero = self.imm(0);
        let any = self.cmp(Cmp::Ne, count, zero);
        let saved = self.condition.replace(any);
        let dst = &args[0][..1];
        if add {
            let old = self.global(&[0], dst, None, 1)?;
            let previous = self.word(&[0], &[old], false)?;
            let step = self.imm(value as u32);
            let sum = self.alu(Alu::Mul, count, step);
            let result = self.alu(Alu::Add, previous, sum);
            self.global(&[0], dst, Some(&[Data(result, None)]), 1)?;
        } else {
            self.global_bytes(&[0], dst, Some(&[Num(value)]), 1)?;
        }
        self.condition = saved;
        self.b.exclusive = true;
        self.final_bins.insert(slot);
        Ok(true)
    }
}
