// SPDX-License-Identifier: MIT OR Apache-2.0
//! Select CDNA VOP3 integer operations before liveness and allocation.
use super::{Alu, Kind, Reg, S, Step};
use amd_isa::TernaryOp as T;

#[derive(Clone, Copy)]
enum Input {
    Reg(Reg),
    Scalar(S),
}

// Reverse VOP2 shifts put the count in SRC0. VOP3 uses value, count.
fn binary(s: &Step) -> Option<(Alu, [Input; 2])> {
    use Input::{Reg as R, Scalar as C};
    match (s.kind, s.inputs.as_slice()) {
        (Kind::Binary(op, false), &[x, y]) => Some((op, [R(x), R(y)])),
        (Kind::ScalarBinary(op, c), &[x]) => Some((op, [R(x), C(c)])),
        _ => None,
    }
}

pub(super) fn select(steps: &mut [Step], level: u8) {
    // Count even dead references conservatively. Never move a computation
    // through an EXEC boundary, a loop update or a control-flow join.
    let mut uses = vec![0u8; steps.len()];
    for step in steps.iter() {
        for &r in &step.inputs {
            uses[r] = uses[r].saturating_add(1);
        }
    }
    let mut begin = 0;
    for i in 0..steps.len() {
        if matches!(
            steps[i].kind,
            Kind::Repeat(..)
                | Kind::Latch
                | Kind::SkipIf
                | Kind::EndSkip
                | Kind::Guard(..)
                | Kind::GuardLt(..)
        ) {
            begin = i + 1;
            continue;
        }
        let Some((outer @ (Alu::Or | Alu::Add | Alu::Shl), args)) = binary(&steps[i]) else {
            continue;
        };
        for j in 0..2 {
            if j == 1 && outer == Alu::Shl {
                break;
            }
            let Input::Reg(r) = args[j] else { continue };
            if r < begin || i - r > 8 || uses[r] != 1 {
                continue;
            }
            let Some((inner, [a, b])) = binary(&steps[r]) else {
                continue;
            };
            let op = match (inner, outer) {
                (Alu::And, Alu::Or) => T::AndOr,
                (Alu::Or, Alu::Or) => T::Or3,
                (Alu::Add, Alu::Add) if level >= 25 => T::Add3,
                (Alu::Shl, Alu::Add) if level >= 25 => T::ShlAdd,
                (Alu::Add, Alu::Shl) if level >= 25 => T::AddShl,
                (Alu::Shl, Alu::Or) if level >= 25 => T::ShlOr,
                _ => continue,
            };
            let inputs = [a, b, args[1 - j]];
            let scalars = inputs.map(|v| match v {
                Input::Reg(_) => None,
                Input::Scalar(s) => Some(s),
            });
            // CDNA permits a single distinct scalar register. Inline
            // integers are free, and these forms have no literal word.
            let mut bus = None;
            if !scalars.iter().flatten().all(|&src| match src {
                S::InlineInt(_) => true,
                S::Sgpr(reg) => *bus.get_or_insert(reg) == reg,
                _ => false,
            }) {
                continue;
            }
            let step = &mut steps[i];
            step.kind = Kind::Ternary(op, scalars);
            step.inputs.clear();
            for input in inputs {
                if let Input::Reg(r) = input {
                    step.inputs.push(r);
                }
            }
            break;
        }
    }
}
