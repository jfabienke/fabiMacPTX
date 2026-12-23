// SPDX-License-Identifier: MIT OR Apache-2.0
//! Operand selection for the reusable, case-independent CDNA compiler.
use super::{Alu, Cmp, Kind, S, Step};

// Only measurement builds can pin a prefix of the pass pipeline.
pub(super) const fn level() -> u8 {
    #[cfg(feature = "hardware-fixtures")]
    if let Some(value) = option_env!("FABIMACPTX_AMD_STEP") {
        let bytes = value.as_bytes();
        if let [b'2', digit @ b'0'..=b'9'] = bytes {
            return 20 + *digit - b'0';
        }
        if let [b'1', digit @ b'0'..=b'9'] = bytes {
            return 10 + *digit - b'0';
        }
        assert!(
            bytes.len() == 1 && bytes[0].is_ascii_digit(),
            "FABIMACPTX_AMD_STEP must be 0..29"
        );
        return bytes[0] - b'0';
    }
    if cfg!(feature = "scalarize") { 29 } else { 26 }
}

fn fold(op: Alu, a: u32, b: u32) -> Option<u32> {
    Some(match op {
        Alu::Add => a.wrapping_add(b),
        Alu::Sub => a.wrapping_sub(b),
        Alu::Mul => a.wrapping_mul(b),
        Alu::And => a & b,
        Alu::Or => a | b,
        Alu::Xor => a ^ b,
        Alu::Shl => a.wrapping_shl(b),
        Alu::Shr => a.wrapping_shr(b),
        _ => return None,
    })
}

// Normalize integer comparisons to inline SRC0. For x < k, invert
// (k - 1) < x only when the predecessor exists in the comparison domain.
fn inline_compare(cmp: Cmp, signed: bool, k: u32, right: bool) -> Option<Kind> {
    let (cmp, k) = match (cmp, right) {
        (Cmp::Eq | Cmp::Ne, _) | (Cmp::Lt | Cmp::Ge, false) => (cmp, k),
        (Cmp::Gt, true) => (Cmp::Lt, k),
        (Cmp::Le, true) => (Cmp::Ge, k),
        (Cmp::Lt | Cmp::Ge, true) | (Cmp::Gt | Cmp::Le, false) => {
            let prev = if signed {
                (k as i32).checked_sub(1)? as u32
            } else {
                k.checked_sub(1)?
            };
            (
                if matches!(cmp, Cmp::Lt | Cmp::Gt) {
                    Cmp::Ge
                } else {
                    Cmp::Lt
                },
                prev,
            )
        }
        _ => return None,
    };
    let src = S::from_u32(k);
    matches!(src, S::InlineInt(_)).then_some(Kind::InlineCompare(cmp, signed, src))
}

// A set bit means the corresponding value bit may be one. This proves
// both an unsigned upper bound and guaranteed low zero bits. Unknown
// values, including all loop-carried destinations, keep every bit set.
fn simplify_ranges(steps: &mut [Step], carried: &[bool]) {
    let mut bits = vec![u32::MAX; steps.len()];
    for i in 0..steps.len() {
        if carried[i] {
            continue;
        }
        let (defs, rest) = steps.split_at_mut(i);
        let s = &mut rest[0];
        let lit = |r: usize| match defs[r].kind {
            Kind::Literal(n) if !carried[r] => Some(n),
            _ => None,
        };
        let mut exact = None;
        let mask = match (s.kind, s.inputs.as_slice()) {
            (Kind::Literal(n), _) => n,
            (Kind::Thread, _) => 1023,
            (Kind::Copy, [a]) => bits[*a],
            (Kind::Select, [_, a, b]) => bits[*a] | bits[*b],
            (Kind::Binary(op, false), &[a, b]) => {
                let (x, y) = (bits[a], bits[b]);
                if let (Some(l), Some(r)) = (lit(a), lit(b)) {
                    exact = fold(op, l, r);
                }
                match op {
                    Alu::And => x & y,
                    Alu::Or | Alu::Xor => x | y,
                    Alu::Shl => lit(b).map_or(u32::MAX, |k| x.wrapping_shl(k)),
                    Alu::Shr => lit(b).map_or(u32::MAX, |k| x.wrapping_shr(k)),
                    Alu::Add | Alu::Sub => {
                        u32::MAX.checked_shl((x | y).trailing_zeros()).unwrap_or(0)
                    }
                    Alu::Mul => u32::MAX
                        .checked_shl(x.trailing_zeros() + y.trailing_zeros())
                        .unwrap_or(0),
                    _ => u32::MAX,
                }
            }
            (Kind::Compare(cmp, signed), &[a, b]) => {
                let (lo, hi) = (lit(a).unwrap_or(0), bits[a]);
                let (min, max) = (lit(b).unwrap_or(0), bits[b]);
                let disjoint = hi < min || max < lo;
                let equal = lo == hi && min == max && lo == min;
                let ordered = !signed || (hi | max) <= i32::MAX as u32;
                exact = match cmp {
                    Cmp::Eq | Cmp::Ne if disjoint || equal => {
                        Some(u32::from(equal == (cmp == Cmp::Eq)))
                    }
                    Cmp::Lt | Cmp::Ge if ordered && (hi < min || lo >= max) => {
                        Some(u32::from((hi < min) == (cmp == Cmp::Lt)))
                    }
                    Cmp::Gt | Cmp::Le if ordered && (lo > max || hi <= min) => {
                        Some(u32::from((lo > max) == (cmp == Cmp::Gt)))
                    }
                    _ => None,
                };
                1
            }
            _ => continue,
        };
        if let Some(n) = exact.or((mask == 0).then_some(0)) {
            s.kind = Kind::Literal(n);
            s.inputs.clear();
            bits[i] = n;
        } else {
            bits[i] = mask;
        }
    }
}

// All predicates here are ordinary 0/1 words. Select itself tests for
// nonzero, so select(p,1,0) can return p only for a proven boolean.
fn boolean_alias(step: &Step, defs: &[Step]) -> Option<usize> {
    let lit = |r: usize| match defs[r].kind {
        Kind::Literal(n) => Some(n),
        _ => None,
    };
    let boolean = |r: usize| {
        matches!(
            defs[r].kind,
            Kind::Compare(..)
                | Kind::InlineCompare(..)
                | Kind::Literal(0..=1)
                | Kind::ScalarBinary(Alu::And, S::InlineInt(1))
        )
    };
    match (step.kind, step.inputs.as_slice()) {
        (Kind::Select, &[p, x, y]) => {
            if x == y {
                return Some(x);
            }
            if let Some(n) = lit(p) {
                return Some(if n == 0 { y } else { x });
            }
            if lit(x) == Some(1) && lit(y) == Some(0) && boolean(p) {
                return Some(p);
            }
        }
        (Kind::Compare(Cmp::Ne, _), &[a, b]) if lit(b) == Some(0) && boolean(a) => return Some(a),
        (Kind::Compare(Cmp::Ne, _), &[a, b]) if lit(a) == Some(0) && boolean(b) => return Some(b),
        (Kind::Binary(op @ (Alu::And | Alu::Or), false), &[a, b]) => {
            if a == b {
                return Some(a);
            }
            for (x, y) in [(a, b), (b, a)] {
                if op == Alu::And && lit(x) == Some(1) && boolean(y) {
                    return Some(y);
                }
                if op == Alu::Or && (lit(x) == Some(u32::MAX) || (lit(x) == Some(1) && boolean(y)))
                {
                    return Some(x);
                }
                // Absorption and idempotence for bitwise operations.
                if let Kind::Binary(inner @ (Alu::And | Alu::Or), false) = defs[y].kind
                    && defs[y].inputs.contains(&x)
                {
                    return Some(if inner == op { y } else { x });
                }
            }
        }
        _ => {}
    }
    None
}

pub(super) fn select_operands(steps: &mut [Step]) {
    if level() == 0 {
        return;
    }
    // Loop-carried values are overwritten at the latch. A constant
    // initializer cannot stand in for later iterations.
    let mut carried = vec![false; steps.len()];
    for s in steps.iter().filter(|s| matches!(s.kind, Kind::Latch)) {
        for pair in s.inputs.as_chunks::<2>().0 {
            carried[pair[0]] = true;
        }
    }
    if level() >= 14 {
        simplify_ranges(steps, &carried);
    }
    // Extending values through a loop backedge can increase spill
    // pressure enough to overflow the signed branch displacement.
    let straight = !steps.iter().any(|s| matches!(s.kind, Kind::Latch));
    let mut aliases: Vec<usize> = (0..steps.len()).collect();
    for i in 0..steps.len() {
        let (defs, rest) = steps.split_at_mut(i);
        let step = &mut rest[0];
        for r in &mut step.inputs {
            *r = aliases[*r];
        }
        if level() >= 15
            && straight
            && let Some(r) = boolean_alias(step, defs)
        {
            aliases[i] = r;
            continue;
        }
        if level() >= 10
            && let Kind::Compare(cmp, signed) = step.kind
        {
            for j in 0..2 {
                let r = step.inputs[j];
                if !carried[r]
                    && let Kind::Literal(k) = defs[r].kind
                    && let Some(kind) = inline_compare(cmp, signed, k, j == 1)
                {
                    step.kind = kind;
                    step.inputs.remove(j);
                    break;
                }
            }
        }
        let Kind::Binary(op, false) = step.kind else {
            continue;
        };
        let [a, b] = step.inputs[..] else { continue };
        let source = |r: usize| if carried[r] { None } else { Some(defs[r].kind) };
        let (left, right) = (source(a), source(b));
        if let (Some(Kind::Literal(x)), Some(Kind::Literal(y))) = (left, right)
            && let Some(n) = fold(op, x, y)
        {
            step.kind = Kind::Literal(n);
            step.inputs.clear();
            continue;
        }
        if level() >= 4 {
            let input = match (op, left, right) {
                (Alu::Add | Alu::Or | Alu::Xor, Some(Kind::Literal(0)), _)
                | (Alu::Mul, Some(Kind::Literal(1)), _)
                | (Alu::And, Some(Kind::Literal(u32::MAX)), _) => Some(b),
                (
                    Alu::Add | Alu::Or | Alu::Xor | Alu::Sub | Alu::Shl | Alu::Shr,
                    _,
                    Some(Kind::Literal(0)),
                )
                | (Alu::Mul, _, Some(Kind::Literal(1)))
                | (Alu::And, _, Some(Kind::Literal(u32::MAX))) => Some(a),
                _ => None,
            };
            if let Some(r) = input
                && straight
            {
                aliases[i] = r;
                continue;
            }
            if op == Alu::Mul {
                let scale = match (left, right) {
                    (Some(Kind::Literal(n)), _) => Some((n, b)),
                    (_, Some(Kind::Literal(n))) => Some((n, a)),
                    _ => None,
                };
                if let Some((n, r)) = scale
                    && n.is_power_of_two()
                {
                    step.kind = Kind::ScalarBinary(Alu::Shl, S::from_u32(n.trailing_zeros()));
                    step.inputs[0] = r;
                    step.inputs.truncate(1);
                    continue;
                }
            }
        }
        let scalar = |src| match src {
            Some(Kind::Scalar(n)) if level() >= 5 => Some(S::Sgpr(amd_isa::Sgpr(n))),
            Some(Kind::Literal(n)) if matches!(S::from_u32(n), S::InlineInt(_)) => {
                Some(S::from_u32(n))
            }
            _ => None,
        };
        // VOP2 permits a scalar only in SRC0. Reverse shifts take the
        // count in that slot. Subtraction must retain its operand order.
        let src = match op {
            Alu::Shl | Alu::Shr => scalar(right).map(|s| (s, a)),
            Alu::Sub => scalar(left).map(|s| (s, b)),
            Alu::Add | Alu::Mul | Alu::And | Alu::Or | Alu::Xor => scalar(left)
                .map(|s| (s, b))
                .or_else(|| scalar(right).map(|s| (s, a))),
            _ => None,
        };
        if let Some((src, other)) = src {
            step.kind = Kind::ScalarBinary(op, src);
            step.inputs[0] = other;
            step.inputs.truncate(1);
        }
    }
}

// Two adjacent scalar accesses may share EXEC. Initialize both load destinations under the original mask. Do not
// hoist the second zero over an input or destination of the first load.
pub(super) fn merge_guarded(code: &mut Vec<super::I>, store: bool) {
    use super::{I, mov, vm};
    let Some(start) = code.len().checked_sub(if store { 12 } else { 13 }) else {
        return;
    };
    let seq = &code[start..];
    let (a, b) = seq.split_at(6);
    let b = &b[usize::from(!store)..];
    if !matches!(a[0], I::ExecMove { restore: false, .. })
        || !matches!(a[1], I::VCmpLt { mask: true, .. })
        || a[..3] != b[..3]
        || a[4] != vm()
        || a[4..] != b[4..]
    {
        return;
    }
    match (a[3], b[3]) {
        (I::GlobalStoreU32 { saddr: x, .. }, I::GlobalStoreU32 { saddr: y, .. })
            if store && x == y => {}
        (
            I::GlobalLoadU32 {
                saddr: x,
                vaddr,
                dst: lo,
                ..
            },
            I::GlobalLoadU32 {
                saddr: y, dst: hi, ..
            },
        ) if !store
            && x == y
            && hi != lo
            && hi != vaddr
            && seq[6] == mov(hi.0, 0)
            && matches!(a[1],I::VCmpLt{rhs,lhs,..} if rhs!=lo && rhs!=hi && lhs==super::X::from_u32(0)) =>
        {
            code[start..start + 7].rotate_right(1);
        }
        _ => return,
    }
    let restore = start + 5 + usize::from(!store);
    code.drain(restore..restore + 4);
    // Only the two halves of one checked relaxed store can use this
    // pair of offsets. Distinct scalar writes retain both drains.
    if matches!((code[start+3], code[start+5]),
        (I::GlobalStoreU32{vaddr:x,saddr:amd_isa::SgprPair(4),offset:0,..},
         I::GlobalStoreU32{vaddr:y,saddr:amd_isa::SgprPair(4),offset:4,..}) if x==y)
    {
        code.remove(start + 4);
    }
}

#[cfg(test)]
mod tests {
    use super::{Alu, Kind, S, Step, fold, select_operands};
    use crate::general::{Cmp, I, emit, mov, number_expressions, reusable_abi};
    use amd_isa::{AmdTarget, Sgpr, SgprPair};
    use std::collections::HashMap;

    fn step(kind: Kind, inputs: &[usize]) -> Step {
        Step {
            kind,
            inputs: inputs.to_vec(),
        }
    }

    #[test]
    fn integer_selection_preserves_order_width_and_loop_updates() {
        assert_eq!(fold(Alu::Add, u32::MAX, 1), Some(0));
        assert_eq!(fold(Alu::Shl, 1, 33), Some(2));
        let mut steps = [
            step(Kind::Thread, &[]),
            step(Kind::Literal(8), &[]),
            step(Kind::Scalar(2), &[]),
            step(Kind::Binary(Alu::Sub, false), &[0, 1]),
            step(Kind::Binary(Alu::Sub, false), &[1, 0]),
            step(Kind::Binary(Alu::Mul, false), &[0, 1]),
            step(Kind::Binary(Alu::Add, false), &[0, 2]),
            step(Kind::Binary(Alu::Mul, true), &[0, 1]),
            step(Kind::Literal(1), &[]),
            step(Kind::Repeat(3), &[]),
            step(Kind::Binary(Alu::Add, false), &[8, 0]),
            step(Kind::Latch, &[8, 10]),
        ];
        select_operands(&mut steps);
        assert!(matches!(steps[3].kind, Kind::Binary(Alu::Sub, false)));
        assert!(matches!(
            steps[4].kind,
            Kind::ScalarBinary(Alu::Sub, S::InlineInt(8))
        ));
        assert!(matches!(
            steps[5].kind,
            Kind::ScalarBinary(Alu::Shl, S::InlineInt(3))
        ));
        assert!(matches!(
            steps[6].kind,
            Kind::ScalarBinary(Alu::Add, S::Sgpr(Sgpr(2)))
        ));
        assert!(matches!(steps[7].kind, Kind::Binary(Alu::Mul, true)));
        assert_eq!(steps[10].inputs, [8, 0]);
    }

    #[test]
    fn local_reuse_respects_distance_control_and_memory() {
        let mut steps = [
            step(Kind::Literal(5), &[]),
            step(Kind::Literal(5), &[]),
            step(Kind::Load(4, 4), &[1]),
            step(Kind::Load(4, 4), &[1]),
            step(Kind::Literal(5), &[]),
            step(Kind::Guard(false), &[4]),
            step(Kind::Literal(5), &[]),
            step(Kind::Select, &[6, 2, 3]),
        ];
        number_expressions(&mut steps, 3);
        assert_eq!(steps[2].inputs, [0]);
        assert_eq!(steps[5].inputs, [4]);
        assert_eq!(steps[7].inputs, [6, 2, 3]);
    }

    fn program(steps: &[Step], threads: u32) -> Result<Vec<I>, String> {
        emit(
            AmdTarget::mi350x(),
            steps,
            &reusable_abi(),
            threads,
            0,
            &mut HashMap::new(),
            None,
        )
        .map(|(code, _)| code)
    }

    #[test]
    fn padded_mask_invalidates_cached_zero() -> Result<(), String> {
        let code = program(
            &[
                step(Kind::Thread, &[]),
                step(Kind::Literal(4), &[]),
                step(Kind::Compare(Cmp::Ge, false), &[0, 1]),
                step(Kind::Store(4, 4), &[1, 2]),
                step(Kind::SharedSync, &[]),
                step(Kind::Compare(Cmp::Le, false), &[0, 1]),
                step(Kind::Store(4, 4), &[1, 5]),
            ],
            65,
        )?;
        assert_eq!(code.iter().filter(|i| **i == mov(2, 0)).count(), 2);
        Ok(())
    }

    #[test]
    fn inline_comparisons_preserve_order_at_integer_boundaries() {
        let limits = [
            0,
            1,
            2,
            63,
            64,
            65,
            i32::MAX as u32,
            i32::MIN as u32,
            u32::MAX - 16,
            u32::MAX - 15,
            u32::MAX,
        ];
        for signed in [false, true] {
            let value = |x: u32| {
                if signed {
                    i64::from(x as i32)
                } else {
                    i64::from(x)
                }
            };
            let compare = |cmp, a, b| match cmp {
                Cmp::Eq => a == b,
                Cmp::Ne => a != b,
                Cmp::Lt => a < b,
                Cmp::Ge => a >= b,
                Cmp::Gt => a > b,
                Cmp::Le => a <= b,
                _ => false,
            };
            for cmp in [Cmp::Eq, Cmp::Ne, Cmp::Lt, Cmp::Ge, Cmp::Gt, Cmp::Le] {
                for right in [true, false] {
                    for k in limits {
                        let Some(Kind::InlineCompare(op, _, S::InlineInt(n))) =
                            super::inline_compare(cmp, signed, k, right)
                        else {
                            continue;
                        };
                        for x in limits {
                            let (a, b) = if right { (x, k) } else { (k, x) };
                            assert_eq!(
                                compare(cmp, value(a), value(b)),
                                compare(op, value(n as u32), value(x))
                            );
                        }
                    }
                }
            }
        }
        assert!(super::inline_compare(Cmp::Lt, false, 0, true).is_none());
        assert!(super::inline_compare(Cmp::Lt, true, i32::MIN as u32, true).is_none());
    }

    #[test]
    fn predicate_survives_arithmetic_but_not_another_compare() -> Result<(), String> {
        let mut steps = vec![
            step(Kind::Thread, &[]),
            step(Kind::Literal(4), &[]),
            step(Kind::Compare(Cmp::Ge, false), &[0, 1]),
            step(Kind::Binary(Alu::Add, false), &[0, 1]),
            step(Kind::Select, &[2, 0, 3]),
            step(Kind::Select, &[2, 3, 4]),
            step(Kind::Store(4, 4), &[0, 5]),
        ];
        let count = |code: &[I]| {
            code.iter()
                .filter(|i| matches!(i, I::VCmpNeU32 { .. }))
                .count()
        };
        assert_eq!(count(&program(&steps, 64)?), 0);
        steps[3].kind = Kind::Compare(Cmp::Eq, false);
        assert_eq!(count(&program(&steps, 64)?), 1);
        Ok(())
    }

    #[test]
    fn cached_literals_stop_at_temporary_clobbers() -> Result<(), String> {
        let code = program(
            &[
                step(Kind::Thread, &[]),
                step(Kind::Literal(1), &[]),
                step(Kind::Store(4, 4), &[0, 1]),
                step(Kind::Ballot, &[0]),
                step(Kind::Literal(1), &[]),
                step(Kind::Store(4, 4), &[0, 4]),
            ],
            64,
        )?;
        assert_eq!(code.iter().filter(|i| **i == mov(3, 1)).count(), 2);
        Ok(())
    }

    #[test]
    fn guarded_loads_keep_both_drains_and_reject_different_guards() -> Result<(), String> {
        use crate::hazards::cooperative;
        use amd_isa::AmdArch;
        let mut steps = [
            step(Kind::Thread, &[]),
            step(Kind::Literal(8), &[]),
            step(Kind::Literal(4), &[]),
            step(Kind::Load(4, 4), &[0, 1]),
            step(Kind::Load(4, 4), &[2, 1]),
            step(Kind::Store(4, 4), &[0, 3]),
            step(Kind::Store(4, 4), &[2, 4]),
        ];
        let code = program(&steps, 64)?;
        let saves = |code: &[I]| {
            code.iter()
                .filter(|i| matches!(i, I::ExecMove { restore: false, .. }))
                .count()
        };
        assert_eq!(saves(&code), 1);
        assert!(cooperative(AmdArch::Cdna4, &code).is_ok());
        let start = code
            .iter()
            .position(|i| matches!(i, I::ExecMove { restore: false, .. }))
            .ok_or("missing save")?;
        for j in [4, 6] {
            let mut bad = code.clone();
            bad[start + j] = I::SNop { count: 0 };
            assert!(cooperative(AmdArch::Cdna4, &bad).is_err());
        }
        steps[4].inputs[1] = 0;
        assert_eq!(saves(&program(&steps, 64)?), 2);
        Ok(())
    }

    #[test]
    fn range_proofs_never_assume_alignment_of_runtime_parameters() {
        let mut steps = [
            step(Kind::Thread, &[]),
            step(Kind::Literal(2), &[]),
            step(Kind::Binary(Alu::Shl, false), &[0, 1]),
            step(Kind::Literal(3), &[]),
            step(Kind::Binary(Alu::And, false), &[2, 3]),
            step(Kind::Load(6, 4), &[0]),
            step(Kind::Binary(Alu::And, false), &[5, 3]),
            step(Kind::Literal(1024), &[]),
            step(Kind::Compare(Cmp::Lt, false), &[0, 7]),
            step(Kind::Compare(Cmp::Lt, true), &[5, 7]),
            step(Kind::Compare(Cmp::Lt, false), &[5, 7]),
        ];
        super::simplify_ranges(&mut steps, &[false; 11]);
        assert!(matches!(steps[4].kind, Kind::Literal(0)));
        assert!(matches!(steps[6].kind, Kind::Binary(..)));
        assert!(matches!(steps[8].kind, Kind::Literal(1)));
        assert!(matches!(steps[9].kind, Kind::Compare(..)));
        assert!(matches!(steps[10].kind, Kind::Compare(..)));
    }

    #[test]
    fn select_only_collapses_for_normalized_predicates() {
        let defs = [
            step(Kind::Thread, &[]),
            step(Kind::Literal(1), &[]),
            step(Kind::Literal(0), &[]),
            step(Kind::Compare(Cmp::Ne, false), &[0, 2]),
        ];
        assert_eq!(
            super::boolean_alias(&step(Kind::Select, &[0, 1, 2]), &defs),
            None
        );
        assert_eq!(
            super::boolean_alias(&step(Kind::Select, &[3, 1, 2]), &defs),
            Some(3)
        );
    }

    #[test]
    fn coalescing_preserves_live_sources() -> Result<(), String> {
        let mut steps = vec![
            step(Kind::Thread, &[]),
            step(Kind::Literal(4), &[]),
            step(Kind::Copy, &[0]),
            step(Kind::Store(4, 4), &[1, 2]),
        ];
        let count = |code: &[I]| {
            code.iter()
                .filter(|i| matches!(i, I::VMovB32 { .. }))
                .count()
        };
        let short = count(&program(&steps, 64)?);
        steps.push(step(Kind::Store(4, 4), &[1, 0]));
        assert_eq!(count(&program(&steps, 64)?), short + 1);
        Ok(())
    }

    #[test]
    fn parameter_pair_releases_low_word_without_clobbering_high() -> Result<(), String> {
        let code = program(
            &[
                step(Kind::Literal(0), &[]),
                step(Kind::LoadPair(6), &[0]),
                step(Kind::High, &[1]),
                step(Kind::Store(4, 4), &[0, 1]),
                step(Kind::Literal(4), &[]),
                step(Kind::Store(4, 4), &[4, 2]),
            ],
            64,
        )?;
        let Some(lo) = code.iter().find_map(|i| match i {
            I::GlobalLoadU32x2 {
                dst,
                saddr: SgprPair(6),
                ..
            } => Some(dst.0),
            _ => None,
        }) else {
            return Err("missing parameter pair".into());
        };
        let stores: Vec<_> = code
            .iter()
            .filter_map(|i| match i {
                I::GlobalStoreU32 { data, .. } => Some(data.0),
                _ => None,
            })
            .collect();
        assert_eq!(stores, [lo, lo + 1]);
        Ok(())
    }
}
