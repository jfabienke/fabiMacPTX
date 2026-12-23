// SPDX-License-Identifier: MIT OR Apache-2.0
//! Deterministic KIR issue time for one converged logical warp.
//! Never expose these objects as hardware timing kernels.
use super::{
    Alu, Cmp, Data, Inst, Kernel, Memory, Num, Op, Reg, Result, Scope, Space, Special, State, Type,
};
use kir::ir::Ordering;

pub(super) struct Timer {
    one: Reg,
    counter: Reg,
    steps: u32,
    limit: u64,
}

impl Timer {
    pub(super) fn new(k: &Kernel, s: &mut State<'_>) -> Result<Option<Self>> {
        if !k
            .blocks
            .iter()
            .flat_map(|b| &b.insts)
            .any(|i| matches!(i.op, Op::Special(Special::Clock64 | Special::GlobalTimer)))
        {
            return Ok(None);
        }
        if s.count > 32
            || s.width != s.count
            || s.spec.serial
            || s.spec.affine_grid
            || s.spec.log.is_some()
        {
            return Err("virtual clock requires one converged warp".into());
        }
        Ok(Some(Self {
            one: s.imm(1),
            counter: s.imm(0),
            steps: 0,
            limit: s.spec.step_limit,
        }))
    }

    pub(super) fn tick(&mut self, s: &mut State<'_>, lanes: &[usize]) -> Result<()> {
        if lanes.len() != s.count || u64::from(self.steps) >= self.limit {
            return Err("divergent or over-budget virtual clock".into());
        }
        self.steps += 1;
        self.counter = s.alu(Alu::Add, self.counter, self.one);
        Ok(())
    }

    pub(super) fn handle(&self, s: &mut State<'_>, lanes: &[usize], i: &Inst) -> Result<bool> {
        let v = match i.op {
            Op::Special(Special::Clock64 | Special::GlobalTimer) => u64::from(self.steps),
            // Single-lane timeout path with an exclusive, quiescent polling
            // word. Repeat every read and invalidate the entire dispatch
            // if the zero assumption ever fails.
            Op::Load(Memory {
                scope: Scope::Gpu,
                order: Ordering::Volatile,
            }) if s.count == 1
                && i.results[0].ty == Type::I32
                && s.types[&i.args[0]] == Type::Ptr(Space::Global) =>
            {
                let ptr = s.get(i.args[0], 0)?;
                let Data(r, None) = s.global(lanes, &[ptr], None, 1)? else {
                    return Err("invalid polling word".into());
                };
                let zero = s.imm(0);
                let failed = s.cmp(Cmp::Ne, r, zero);
                s.fault = Some(if let Some(prev) = s.fault {
                    s.alu(Alu::Or, prev, failed)
                } else {
                    failed
                });
                s.b.exclusive = true;
                0
            }
            _ => return Ok(false),
        };
        for &lane in lanes {
            s.put(i.results[0].id, lane, Num(v))?;
        }
        Ok(true)
    }

    pub(super) fn finish(self, s: &mut State<'_>) {
        // Keep the emitted clock chain live even for a delay without an
        // output parameter. Reference issues are checked separately in eval.
        let expected = s.imm(self.steps);
        let failed = s.cmp(Cmp::Ne, self.counter, expected);
        s.fault = Some(if let Some(prev) = s.fault {
            s.alu(Alu::Or, prev, failed)
        } else {
            failed
        });
        s.b.ticks = Some(self.steps);
    }
}
