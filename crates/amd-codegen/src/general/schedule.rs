// SPDX-License-Identifier: MIT OR Apache-2.0
//! Bounded VMEM scheduling after physical register allocation.
use super::{I, V, X, vm};

fn independent(inst: I, pending: &[bool; 256]) -> bool {
    let free = |r: V| !pending[usize::from(r.0)];
    let ready = |x: X| !matches!(x,X::Vgpr(r) if !free(r));
    match inst {
        I::VMovB32 { dst, src } => free(dst) && ready(src),
        I::VAndB32 { dst, lhs, rhs }
        | I::VOrB32 { dst, lhs, rhs }
        | I::VXorB32 { dst, lhs, rhs }
        | I::VAddU32 { dst, lhs, rhs }
        | I::VSubU32 { dst, lhs, rhs }
        | I::VAddF32 { dst, lhs, rhs }
        | I::VMulF32 { dst, lhs, rhs }
        | I::VLshlrevB32 {
            dst,
            shift: lhs,
            src: rhs,
        }
        | I::VLshrrevB32 {
            dst,
            shift: lhs,
            src: rhs,
        }
        | I::VCndMaskB32 {
            dst,
            false_src: lhs,
            true_src: rhs,
        } => free(dst) && ready(lhs) && free(rhs),
        I::VTernary { dst, src, .. } if super::opt::level() >= 26 => {
            free(dst) && src.into_iter().all(ready)
        }
        I::VMulLoU32 { dst, lhs, rhs } => free(dst) && ready(lhs) && ready(rhs),
        I::VFmaF32 { dst, a, b, c } => free(dst) && free(a) && free(b) && free(c),
        I::VCmpLt {
            lhs,
            rhs,
            mask: false,
            ..
        }
        | I::VCmpEqU32 { lhs, rhs }
        | I::VCmpNeU32 { lhs, rhs } => ready(lhs) && free(rhs),
        _ => false,
    }
}

// Only cross instructions with one VGPR result and no implicit writes.
// VCC consumers/producers, EXEC changes, memory and waits stop the search.
fn valu_dst(inst: I) -> Option<V> {
    match inst {
        I::VMovB32 { dst, .. }
        | I::VAndB32 { dst, .. }
        | I::VOrB32 { dst, .. }
        | I::VXorB32 { dst, .. }
        | I::VAddU32 { dst, .. }
        | I::VSubU32 { dst, .. }
        | I::VAddF32 { dst, .. }
        | I::VMulF32 { dst, .. }
        | I::VLshlrevB32 { dst, .. }
        | I::VLshrrevB32 { dst, .. }
        | I::VMulLoU32 { dst, .. }
        | I::VTernary { dst, .. }
        | I::VFmaF32 { dst, .. } => Some(dst),
        _ => None,
    }
}

// Fill a load-use gap with a later independent operation. Keep the order
// of all skipped operations. The two tests cover RAW/WAW and WAR respectively.
fn fill_gap(code: &mut [I], pending: &[bool; 256]) {
    let Some(dst) = valu_dst(code[0]) else { return };
    if independent(code[0], pending) {
        return;
    }
    let mut blocked = *pending;
    blocked[usize::from(dst.0)] = true;
    let mut written = [false; 256];
    for i in 1..code.len().min(7) {
        let Some(dst) = valu_dst(code[i]) else { break };
        let reg = usize::from(dst.0);
        if independent(code[i], &blocked) {
            written[reg] = true;
            if code[..i].iter().all(|&inst| independent(inst, &written)) {
                code[..=i].rotate_right(1);
                break;
            }
            written[reg] = false;
        }
        blocked[reg] = true;
    }
}

fn load(inst: I) -> Option<(V, V, usize)> {
    match inst {
        I::GlobalLoadU32 { dst, vaddr, .. }
        | I::GlobalLoadU8 { dst, vaddr, .. }
        | I::GlobalLoadU16 { dst, vaddr, .. } => Some((dst, vaddr, 1)),
        I::GlobalLoadU32x2 { dst, vaddr, .. } => Some((dst, vaddr, 2)),
        _ => None,
    }
}

// Spill stores use a private frame per physical lane. Only remove the
// preceding drain for distinct aligned words in that frame. A group
// always ends in a full drain before any other instruction can issue.
pub(super) fn group_spill_store(code: &mut Vec<I>, data: V, offset: i32, frame: i32) -> bool {
    use amd_isa::SgprPair;
    let vaddr = V(8);
    let saddr = SgprPair(20);
    let mut store = I::GlobalStoreU32 {
        data,
        vaddr,
        saddr,
        offset,
    };
    let mut words = 0;
    if offset >= 0 && offset % 4 == 0 && offset <= frame - 4 && code.last() == Some(&vm()) {
        for &inst in code.iter().rev().skip(1).take(4) {
            let (other, bytes) = match inst {
                I::GlobalStoreU32 {
                    vaddr: V(8),
                    saddr: SgprPair(20),
                    offset,
                    ..
                } => (offset, 4),
                I::GlobalStoreU32x2 {
                    vaddr: V(8),
                    saddr: SgprPair(20),
                    offset,
                    ..
                } => (offset, 8),
                _ => break,
            };
            if other < 0
                || other % bytes != 0
                || other > frame - bytes
                || (other..other + bytes).contains(&offset)
            {
                words = 0;
                break;
            }
            words += bytes / 4;
        }
    }
    let share = (1..4).contains(&words);
    if share {
        code.pop();
        // The scratch allocator supplies an aligned base. Frame stride
        // and slot offset must preserve alignment in every lane.
        if frame % 8 == 0
            && offset % 8 == 4
            && let Some(&I::GlobalStoreU32 {
                data: lo,
                offset: first,
                ..
            }) = code.last()
            && first == offset - 4
            && lo.0.is_multiple_of(2)
            && lo.0 + 1 == data.0
        {
            code.pop();
            store = I::GlobalStoreU32x2 {
                data: lo,
                vaddr,
                saddr,
                offset: first,
            };
        }
    }
    code.extend([store, vm()]);
    share
}

// Delay only whole vmcnt(0) drains. Up to four independent reads can
// share a wait. Preserve exact code length for branches and indexed sync
// metadata, and leave the verifier's guarded transfer sequences intact.
pub(super) fn defer_load_waits(code: &mut Vec<I>, unindexed: bool) {
    let merge = unindexed && !code.iter().any(|i| matches!(i, I::SBranchScc1(_)));
    schedule_reads(code, merge, None, false);
}

// Branch targets in the reusable emitter immediately follow a countdown
// initializer or skip terminator, or point at a relay branch. Each is a
// scheduling boundary. Only one-dword vmcnt(0) instructions disappear.
// Return savings relative to defer_load_waits: all removed waits when
// indexed, otherwise just the additional waits saved under EXEC masks.
pub(super) fn group_load_waits(
    code: &mut Vec<I>,
    branches: &[(usize, usize)],
    sync: &mut HashMap<usize, super::SyncScope>,
) -> Result<usize, String> {
    let mut removed = Vec::new();
    let indexed = !branches.is_empty() || !sync.is_empty();
    let masked = schedule_reads(code, true, indexed.then_some(&mut removed), true);
    if removed.is_empty() {
        return Ok(masked);
    }
    let shift = |ip| removed.partition_point(|&pos| pos < ip);
    for &(from, to) in branches {
        let n = shift(from);
        let Some(I::SBranchScc1(delta)) = code.get_mut(from - n) else {
            return Err("missing scheduled branch".into());
        };
        *delta = i16::try_from(isize::from(*delta) + n as isize - shift(to) as isize)
            .map_err(|_| "scheduled branch out of range")?;
    }
    if !sync.is_empty() {
        *sync = std::mem::take(sync)
            .into_iter()
            .map(|(ip, scope)| (ip - shift(ip), scope))
            .collect();
    }
    Ok(removed.len())
}

fn schedule_reads(
    code: &mut Vec<I>,
    merge: bool,
    mut removed: Option<&mut Vec<usize>>,
    paired: bool,
) -> usize {
    let mut masked = 0;
    let mut pending = [false; 256];
    let (mut n, mut read, mut write) = (0, 0, 0);
    let mut guarded = false;
    while read < code.len() {
        if n > 0 && super::opt::level() >= 26 {
            fill_gap(&mut code[read..], &pending);
        }
        let inst = code[read];
        // Both words execute under the same mask. Keep the final drain
        // before restoring EXEC and preserve the original access order.
        if paired
            && guarded
            && let Some(
                [
                    I::GlobalLoadU32 {
                        dst: lo, saddr: x, ..
                    },
                    a,
                    I::GlobalLoadU32 {
                        dst: hi,
                        saddr: y,
                        vaddr,
                        ..
                    },
                    b,
                    I::ExecMove { restore: true, .. },
                ],
            ) = code.get(read..read + 5)
            && lo != hi
            && lo != vaddr
            && x == y
            && *a == vm()
            && *b == vm()
        {
            code[write] = inst;
            masked += 1;
            if let Some(skips) = &mut removed {
                skips.push(read + 1);
            }
            write += 1;
            read += 2;
            continue;
        }
        let candidate = load(inst).filter(|_| !guarded && code.get(read + 1) == Some(&vm()));
        if n > 0 {
            let safe = if let Some((dst, addr, words)) = candidate {
                let first = usize::from(dst.0);
                merge
                    && n < 4
                    && !pending[usize::from(addr.0)]
                    && !pending[first..first + words].contains(&true)
            } else {
                independent(inst, &pending)
            };
            if !safe {
                code[write] = vm();
                write += 1;
                n = 0;
                pending.fill(false);
            }
        }
        code[write] = inst;
        write += 1;
        read += 1;
        if let Some((dst, _, words)) = candidate {
            let first = usize::from(dst.0);
            if n > 0
                && let Some(skips) = &mut removed
            {
                skips.push(read);
            }
            pending[first..first + words].fill(true);
            n += 1;
            read += 1;
        }
        if let I::ExecMove { restore, .. } = inst {
            guarded = !restore;
        }
    }
    if n > 0 {
        code[write] = vm();
        write += 1;
    }
    code.truncate(write);
    masked
}

use super::{Kind, Step};
pub(super) fn reload_region(s: &Step) -> bool {
    !matches!(
        s.kind,
        Kind::PanelScale(_)
            | Kind::Ballot
            | Kind::Exchange
            | Kind::Guard(..)
            | Kind::GuardLt(..)
            | Kind::Repeat(..)
            | Kind::Latch
            | Kind::SkipIf
            | Kind::EndSkip
            | Kind::SharedSync
            | Kind::ConditionalSync
            | Kind::ConditionalWarp
            | Kind::ScopedSync(..)
            | Kind::SegmentSync(_)
    )
}

// Store the next instruction using each spilled operand. Latches have
// variable arity and end the region. All ordinary operations have at
// most three inputs. Scan equal operands in reverse source order too.
pub(super) fn next_reloads(steps: &[Step], live: &[bool], spilled: &[bool]) -> Vec<[usize; 3]> {
    let mut next = vec![[usize::MAX; 3]; steps.len()];
    let mut future = HashMap::new();
    for (i, s) in steps.iter().enumerate().rev() {
        if !live[i] {
            continue;
        }
        if !reload_region(s) {
            future.clear();
            continue;
        }
        for (slot, &r) in next[i].iter_mut().zip(&s.inputs).rev() {
            if spilled[r] {
                *slot = future.insert(r, i).unwrap_or(usize::MAX);
            }
        }
    }
    next
}

// Delay pure materializations until the first read in the same EXEC region.
// Preserve the order of every other instruction, including adjacent load
// pairs and their high-word projection. A latch target is a definition.
pub(super) fn late_constants(steps: &mut Vec<Step>) {
    let n = steps.len();
    let mut first = vec![n; n];
    let mut barrier = n;
    for (i, s) in steps.iter().enumerate().rev() {
        if matches!(
            s.kind,
            Kind::Latch
                | Kind::Repeat(..)
                | Kind::Guard(..)
                | Kind::GuardLt(..)
                | Kind::SkipIf
                | Kind::EndSkip
                | Kind::PanelScale(_)
                | Kind::ConditionalWarp
                | Kind::ConditionalSync
                | Kind::SharedSync
                | Kind::ScopedSync(..)
                | Kind::SegmentSync(_)
        ) {
            barrier = i;
        }
        for &r in &s.inputs {
            first[r] = i;
        }
        if !matches!(s.kind, Kind::Literal(_) | Kind::Scalar(_) | Kind::Thread)
            || first[i] >= barrier
            || first[i] <= i + 1
            || matches!(steps[first[i]].kind, Kind::Select)
        {
            first[i] = i;
        }
    }
    let mut map = vec![n; n];
    let mut ordered = Vec::with_capacity(n);
    for i in 0..n {
        if first[i] != i {
            continue;
        }
        for &r in &steps[i].inputs {
            if first[r] == i && map[r] == n {
                map[r] = ordered.len();
                ordered.push(Step {
                    kind: steps[r].kind,
                    inputs: Vec::new(),
                });
            }
        }
        map[i] = ordered.len();
        ordered.push(Step {
            kind: steps[i].kind,
            inputs: std::mem::take(&mut steps[i].inputs),
        });
    }
    for s in &mut ordered {
        for r in &mut s.inputs {
            *r = map[*r];
        }
    }
    *steps = ordered;
}

use std::collections::HashMap;

// A reusable dispatch binds parameter and constant images independently
// from the writable arena. Only those two immutable classes survive an
// arena store. Track exact address, transfer width and predicate together.
pub(super) fn reuse_loads(steps: &mut [Step]) {
    if steps.iter().any(|s| matches!(s.kind, Kind::Latch)) {
        return;
    }
    let mut aliases = (0..steps.len()).collect::<Vec<_>>();
    let mut readonly = HashMap::new();
    let mut arena = HashMap::new();
    let mut i = 0;
    while i < steps.len() {
        for r in &mut steps[i].inputs {
            *r = aliases[*r];
        }
        let kind = steps[i].kind;
        match kind {
            Kind::Load(slot @ (4 | 6 | 8), _) | Kind::LoadPair(slot @ 6) => {
                let pair = matches!(kind, Kind::LoadPair(_));
                if pair
                    && !steps
                        .get(i + 1)
                        .is_some_and(|s| matches!(s.kind, Kind::High) && s.inputs == [i])
                {
                    i += 1;
                    continue;
                }
                let addr = steps[i].inputs[0];
                let key = match steps[addr].kind {
                    Kind::Literal(off) => Ok(off),
                    _ => Err(addr),
                };
                let table = if slot == 4 { &mut arena } else { &mut readonly };
                let old = table
                    .entry((kind, key, steps[i].inputs.get(1).copied()))
                    .or_insert(i);
                if i - *old > 512 {
                    *old = i;
                }
                if *old != i {
                    for j in 0..=usize::from(pair) {
                        aliases[i + j] = *old + j;
                        steps[i + j] = Step {
                            kind: Kind::Literal(0),
                            inputs: Vec::new(),
                        };
                    }
                }
                i += usize::from(pair);
            }
            Kind::Guard(..) | Kind::GuardLt(..) | Kind::SkipIf | Kind::EndSkip => {
                arena.clear();
                readonly.clear();
            }
            Kind::Store(..)
            | Kind::StoreHigh
            | Kind::Atomic(..)
            | Kind::Fence
            | Kind::SharedSync
            | Kind::ConditionalSync
            | Kind::ConditionalWarp
            | Kind::ScopedSync(..)
            | Kind::SegmentSync(..)
            | Kind::Exchange
            | Kind::SharedAtomic(..)
            | Kind::SharedAdd => arena.clear(),
            _ => {}
        }
        i += 1;
    }
}

// Prefetch at most two complete aligned quads from the immutable parameter
// image. Every byte must have an unconditional literal-address load. Loops
// reserve s24..31 for counters, so they never enter this path.
pub(super) fn scalar_params(steps: &mut [Step], size: usize) -> Vec<I> {
    // The broader promotion experiment adds a drain and SGPR pressure
    // on short kernels. Keep those policies for measurements only.
    parameter_loads(steps, size, matches!(super::opt::level(), 27 | 28))
}

fn parameter_loads(steps: &mut [Step], size: usize, pairs: bool) -> Vec<I> {
    use amd_isa::{SgprPair, SgprQuad};
    if size < (if pairs { 8 } else { 16 })
        || steps.iter().any(|s| {
            matches!(
                s.kind,
                Kind::Repeat(..)
                    | Kind::Latch
                    | Kind::SkipIf
                    | Kind::EndSkip
                    | Kind::Guard(..)
                    | Kind::GuardLt(..)
            )
        })
    {
        return Vec::new();
    }
    let mut quads = std::collections::BTreeMap::<u32, (u8, usize)>::new();
    let mut reads = Vec::new();
    for (i, s) in steps.iter().enumerate() {
        let words = match s.kind {
            Kind::Load(6, 4) => 1,
            Kind::LoadPair(6)
                if steps
                    .get(i + 1)
                    .is_some_and(|h| matches!(h.kind, Kind::High) && h.inputs == [i]) =>
            {
                2
            }
            _ => continue,
        };
        let [addr] = s.inputs[..] else { continue };
        let Kind::Literal(off) = steps[addr].kind else {
            continue;
        };
        let base = off & !15;
        if !off.is_multiple_of(4 * words)
            || off as usize + 4 * words as usize > size
            || (!pairs && base as usize + 16 > size)
        {
            continue;
        }
        let first = (off - base) / 4;
        let (mask, count) = quads.entry(base).or_default();
        *mask |= ((1 << words) - 1) << first;
        *count += 1;
        reads.push((i, base, first, words));
    }
    let mut prologue = Vec::new();
    for (&base, &(mask, count)) in &quads {
        if mask != 15 || (count < 3 && !pairs) {
            continue;
        }
        let dst = 24 + 4 * prologue.len() as u8;
        prologue.push(I::SLoad128 {
            dst: SgprQuad(dst),
            base: SgprPair(6),
            offset: base as i32,
        });
        for &(i, offset, first, words) in &reads {
            if base != offset {
                continue;
            }
            for word in 0..words {
                let s = &mut steps[i + word as usize];
                s.kind = Kind::Scalar(dst + (first + word) as u8);
                s.inputs.clear();
            }
        }
        if prologue.len() == 2 {
            break;
        }
    }
    // Remaining complete 8-byte parameter pairs occupy free aligned SGPRs.
    // Never fetch padding, a masked load, or a byte outside the parameter image.
    if pairs {
        let mut dst = 24 + 4 * prologue.len() as u8;
        for (base, (mask, _)) in quads {
            if mask == 15 {
                continue;
            }
            for start in [0, 2] {
                if dst >= 32 {
                    return prologue;
                }
                if mask & (3 << start) != 3 << start {
                    continue;
                }
                let Some(offset) = base
                    .checked_add(4 * start)
                    .and_then(|n| i32::try_from(n).ok())
                else {
                    continue;
                };
                prologue.push(I::SLoad64 {
                    dst: SgprPair(dst),
                    base: SgprPair(6),
                    offset,
                });
                for &(i, off, first, words) in &reads {
                    if off != base || first / 2 != start / 2 {
                        continue;
                    }
                    for word in 0..words {
                        let s = &mut steps[i + word as usize];
                        s.kind = Kind::Scalar(dst + (first - start + word) as u8);
                        s.inputs.clear();
                    }
                }
                dst += 2;
            }
        }
    }
    prologue
}

// Consume known-uniform parameter words in VALU SRC0 after address
// combination. Never reinterpret a lane value or a loop initializer.
pub(super) fn uniform_operands(steps: &mut [Step]) -> bool {
    select_uniform(steps, false)
}

// s2 is the workgroup ID. The reusable kernarg prologue initializes
// s12..s14 (grid) and s15..s16 (arena and shared lengths) once per dispatch.
// Do not forward through mutable loop registers or predicated regions.
pub(super) fn dispatch_operands(steps: &mut [Step]) -> bool {
    if steps.iter().any(|s| {
        matches!(
            s.kind,
            Kind::Repeat(..)
                | Kind::Latch
                | Kind::SkipIf
                | Kind::EndSkip
                | Kind::Guard(..)
                | Kind::GuardLt(..)
                | Kind::PanelScale(..)
        )
    }) {
        return false;
    }
    select_uniform(steps, true)
}

fn select_uniform(steps: &mut [Step], dispatch: bool) -> bool {
    let mut changed = false;
    use super::{Alu, S, Sgpr};
    for i in 0..steps.len() {
        let (defs, users) = steps.split_at_mut(i);
        let step = &mut users[0];
        let source = |r: usize| match defs.get(r)?.kind {
            Kind::Scalar(n @ 24..=31) => Some(S::Sgpr(Sgpr(n))),
            Kind::Scalar(n @ (2 | 12..=16)) if dispatch => Some(S::Sgpr(Sgpr(n))),
            _ => None,
        };
        match (step.kind, step.inputs.as_slice()) {
            (Kind::Binary(op, false), &[a, b]) => {
                let selected = match op {
                    Alu::Add | Alu::Mul | Alu::And | Alu::Or | Alu::Xor => source(a)
                        .map(|s| (s, b))
                        .or_else(|| source(b).map(|s| (s, a))),
                    Alu::Sub => source(a).map(|s| (s, b)),
                    Alu::Shl | Alu::Shr => source(b).map(|s| (s, a)),
                    _ => None,
                };
                if let Some((s, value)) = selected {
                    changed = true;
                    step.kind = Kind::ScalarBinary(op, s);
                    step.inputs[0] = value;
                    step.inputs.truncate(1);
                }
            }
            (Kind::Ternary(op, mut slots), _) => {
                let mut bus = slots
                    .iter()
                    .flatten()
                    .copied()
                    .find(|s| matches!(s, S::Sgpr(_)));
                let mut j = 0;
                for slot in &mut slots {
                    if slot.is_some() {
                        continue;
                    }
                    if let Some(s) = source(step.inputs[j])
                        && bus.is_none_or(|b| b == s)
                    {
                        changed = true;
                        bus = Some(s);
                        *slot = Some(s);
                        step.inputs.remove(j);
                    } else {
                        j += 1;
                    }
                }
                step.kind = Kind::Ternary(op, slots);
            }
            _ => {}
        }
    }
    changed
}

#[cfg(test)]
mod tests {
    use super::{I, Kind, Step, V, X, defer_load_waits, reuse_loads, scalar_params, vm};
    use crate::general::{Alu, emit, mov, number_expressions, reusable_abi};
    use amd_isa::{AmdTarget, SgprPair, SgprQuad};
    use std::collections::HashMap;

    fn step(kind: Kind, args: &[usize]) -> Step {
        Step {
            kind,
            inputs: args.to_vec(),
        }
    }
    fn program(steps: &[Step]) -> Result<Vec<I>, String> {
        emit(
            AmdTarget::mi350x(),
            steps,
            &reusable_abi(),
            64,
            0,
            &mut HashMap::new(),
            Some(super::super::RuntimeEmit {
                global_spills: true,
                group_stores: false,
                branches: None,
                pressure_limit: None,
                pack: false,
                prefetch: &[],
                direct_tid: false,
            }),
        )
        .map(|(code, _)| code)
    }
    #[test]
    fn direct_work_item_id_never_becomes_a_latch_destination() -> Result<(), String> {
        use crate::general::RuntimeEmit;
        let generate = |steps: &[Step]| {
            emit(
                AmdTarget::mi350x(),
                steps,
                &reusable_abi(),
                64,
                0,
                &mut HashMap::new(),
                Some(RuntimeEmit {
                    global_spills: true,
                    group_stores: false,
                    branches: None,
                    pressure_limit: None,
                    pack: false,
                    prefetch: &[],
                    direct_tid: true,
                }),
            )
            .map(|(code, _)| code)
        };
        let mut steps = vec![
            step(Kind::Thread, &[]),
            step(Kind::Literal(4), &[]),
            step(Kind::Store(4, 4), &[1, 0]),
        ];
        let copy = |inst: &I| {
            matches!(
                inst,
                I::VMovB32 {
                    src: X::Vgpr(V(0)),
                    ..
                }
            )
        };
        assert!(!generate(&steps)?.iter().any(copy));
        steps.extend([
            step(Kind::Repeat(2), &[]),
            step(Kind::Binary(Alu::Add, false), &[0, 1]),
            step(Kind::Copy, &[4]),
            step(Kind::Latch, &[0, 5]),
        ]);
        let code = generate(&steps)?;
        assert!(code.iter().any(copy));
        assert!(
            !code
                .iter()
                .any(|i| matches!(i, I::VMovB32 { dst: V(0), .. }))
        );
        Ok(())
    }

    fn load(dst: u8, vaddr: u8) -> I {
        I::GlobalLoadU32 {
            dst: V(dst),
            vaddr: V(vaddr),
            saddr: SgprPair(4),
            offset: 0,
        }
    }

    #[test]
    fn arithmetic_overwrites_only_a_dying_word() -> Result<(), String> {
        let code = program(&[
            step(Kind::Thread, &[]),
            step(Kind::Literal(8), &[]),
            step(Kind::Binary(Alu::Add, false), &[0, 1]),
            step(Kind::Store(4, 4), &[0, 2]),
        ])?;
        assert!(
            code.iter()
                .any(|i| matches!(i,I::VAddU32{dst,lhs:X::Vgpr(a),rhs} if dst==rhs && dst!=a))
        );
        Ok(())
    }

    #[test]
    fn late_materializations_remap_uses_and_respect_control_regions() {
        let mut steps = vec![
            step(Kind::Thread, &[]),
            step(Kind::Literal(123), &[]),
            step(Kind::LoadPair(6), &[0]),
            step(Kind::High, &[2]),
            step(Kind::Binary(Alu::Add, false), &[1, 1]),
            step(Kind::Scalar(2), &[]),
            step(Kind::Repeat(2), &[]),
            step(Kind::Binary(Alu::Add, false), &[5, 4]),
            step(Kind::Latch, &[5, 7]),
        ];
        super::late_constants(&mut steps);
        assert!(matches!(steps[1].kind, Kind::LoadPair(6)));
        assert_eq!(steps[2].inputs, [1]);
        assert!(matches!(steps[3].kind, Kind::Literal(123)));
        assert_eq!(steps[4].inputs, [3, 3]);
        assert!(matches!(steps[5].kind, Kind::Scalar(2)));
        assert_eq!(steps[8].inputs, [5, 7]);
    }

    #[test]
    fn reload_lookahead_stops_at_masks_and_loop_edges() {
        let read = step(Kind::Binary(Alu::Add, false), &[0, 0]);
        for boundary in [
            Kind::Guard(false),
            Kind::SharedSync,
            Kind::SkipIf,
            Kind::Latch,
        ] {
            let steps = [
                step(Kind::Thread, &[]),
                read.clone(),
                read.clone(),
                read.clone(),
                step(boundary, &[]),
                read.clone(),
            ];
            let live = [true, true, false, true, true, true];
            let next = super::next_reloads(&steps, &live, &[true; 6]);
            assert_eq!(next[1], [1, 3, usize::MAX]);
            assert_eq!(next[3], [3, usize::MAX, usize::MAX]);
            assert_eq!(next[4], [usize::MAX; 3]);
            let resident = super::next_reloads(&steps, &live, &[false; 6]);
            assert_eq!(resident, [[usize::MAX; 3]; 6]);
        }
    }

    #[test]
    fn spill_reuse_reduces_lds_and_global_reads_and_preserves_writes() -> Result<(), String> {
        let mut steps = vec![step(Kind::Thread, &[]), step(Kind::Literal(3), &[])];
        for _ in 0..270 {
            steps.push(step(Kind::Binary(Alu::Add, false), &[0, 1]));
        }
        for r in 2..272 {
            for _ in 0..3 {
                steps.push(step(Kind::Store(4, 4), &[0, r]));
            }
        }
        let mut synchronized = steps[..272].to_vec();
        for store in &steps[272..] {
            synchronized.push(store.clone());
            synchronized.push(step(Kind::SharedSync, &[]));
        }
        for threads in [64, 1024] {
            let build = |graph: &[Step], pressure_limit| {
                emit(
                    AmdTarget::mi350x(),
                    graph,
                    &reusable_abi(),
                    threads,
                    0,
                    &mut HashMap::new(),
                    Some(super::super::RuntimeEmit {
                        global_spills: true,
                        group_stores: false,
                        branches: None,
                        pressure_limit,
                        pack: false,
                        prefetch: &[],
                        direct_tid: false,
                    }),
                )
            };
            let (before, base) = build(&steps, None)?;
            let (after, trial) = build(&steps, Some(base.spills))?;
            let (_, drained) = build(&synchronized, Some(base.spills))?;
            assert_eq!(drained.loads, base.loads);
            assert!(trial.spills > 0);
            assert_eq!(trial.spills, base.spills);
            assert_eq!(trial.stores, base.stores);
            // The final spilled definition remains in v7 across all three
            // reads. Other spills need one reload each. Synchronization
            // still forces a fresh read of every value, including v7.
            assert_eq!((trial.loads + 1) * 3, base.loads);
            assert_eq!(trial.frame, base.frame);
            assert_eq!(trial.frame > 0, threads == 1024);
            if threads == 64 {
                assert!(
                    crate::hazards::lds_size(&after, threads)
                        < crate::hazards::lds_size(&before, threads)
                );
            }
            for (code, report) in [(&before, base), (&after, trial)] {
                let loads = code
                    .iter()
                    .filter(|i| {
                        matches!(
                            i,
                            I::DsSingle { write: false, .. }
                                | I::GlobalLoadU32 {
                                    saddr: SgprPair(20),
                                    ..
                                }
                        )
                    })
                    .count();
                let stores = code
                    .iter()
                    .filter(|i| {
                        matches!(
                            i,
                            I::DsSingle { write: true, .. }
                                | I::GlobalStoreU32 {
                                    saddr: SgprPair(20),
                                    ..
                                }
                        )
                    })
                    .count();
                assert_eq!((report.loads, report.stores), (loads, stores));
            }
        }
        Ok(())
    }

    #[test]
    fn spill_recipes_inline_only_encodable_final_sources() -> Result<(), String> {
        let target = AmdTarget::mi350x();
        for n in [17, 0x1234_5678] {
            let mut steps = vec![step(Kind::Thread, &[])];
            steps.extend((0..250).map(|_| step(Kind::Literal(n), &[])));
            let mut sum = 0;
            for r in 1..=250 {
                steps.push(step(Kind::Binary(Alu::Add, false), &[r, sum]));
                sum = steps.len() - 1;
            }
            steps.push(step(Kind::Store(4, 4), &[0, sum]));
            let (code, allocation) = emit(
                target,
                &steps,
                &reusable_abi(),
                64,
                0,
                &mut HashMap::new(),
                Some(super::super::RuntimeEmit {
                    global_spills: true,
                    group_stores: false,
                    branches: None,
                    pressure_limit: Some(0),
                    pack: false,
                    prefetch: &[],
                    direct_tid: true,
                }),
            )?;
            amd_isa::encode_program(target.arch(), &code).map_err(|e| e.to_string())?;
            assert_eq!(allocation.spills, 0);
            let inline = code
                .iter()
                .filter(|inst| {
                    matches!(
                        inst,
                        I::VAddU32 {
                            lhs: X::Scalar(amd_isa::ScalarSrc::InlineInt(17)),
                            ..
                        }
                    )
                })
                .count();
            // The first add takes over a dying register. Only the eight
            // values above the 242-word limit need rematerialization.
            assert_eq!(
                (inline, allocation.recreated),
                if n == 17 { (8, 0) } else { (0, 8) }
            );
        }
        Ok(())
    }

    #[test]
    fn spilled_literals_are_recreated_without_memory_traffic() -> Result<(), String> {
        let mut steps = vec![step(Kind::Thread, &[])];
        for k in 2..=250 {
            steps.push(step(Kind::Literal(k), &[]));
        }
        for r in 1..=249 {
            steps.push(step(Kind::Store(4, 4), &[0, r]));
        }
        let code = program(&steps)?;
        assert!(!code.iter().any(|i| matches!(
            i,
            I::DsSingle { .. }
                | I::GlobalLoadU32 { .. }
                | I::GlobalStoreU32 {
                    saddr: SgprPair(20),
                    ..
                }
        )));
        assert_eq!(
            code.iter()
                .filter(|i| matches!(i, I::GlobalStoreU32 { .. }))
                .count(),
            249
        );
        Ok(())
    }

    #[test]
    fn overlapping_values_share_beyond_local_window() {
        let mut steps = vec![step(Kind::Literal(9), &[])];
        for _ in 0..50 {
            steps.push(step(Kind::Thread, &[]));
        }
        steps.push(step(Kind::Literal(9), &[]));
        steps.push(step(Kind::Store(4, 4), &[0, 51]));
        number_expressions(&mut steps, 48);
        assert_eq!(steps[52].inputs, [0, 0]);
    }

    #[test]
    fn combine_preserves_control_uses_shift_order_and_scalar_limits() {
        use crate::general::{S, Sgpr, combine::select};
        let add = Kind::Binary(Alu::Add, false);
        let shl = Kind::Binary(Alu::Shl, false);
        let base = || {
            vec![
                step(Kind::Thread, &[]),
                step(Kind::Literal(4), &[]),
                step(add, &[0, 1]),
            ]
        };
        let mut steps = base();
        // a << (b+c) cannot become (b+c) << a.
        steps.push(step(shl, &[0, 2]));
        select(&mut steps, 26);
        assert!(steps[3].kind == shl);
        for barrier in [
            Kind::Guard(false),
            Kind::SkipIf,
            Kind::Repeat(2),
            Kind::Latch,
        ] {
            let mut steps = base();
            steps.extend([step(barrier, &[]), step(add, &[2, 0])]);
            select(&mut steps, 26);
            assert!(steps[4].kind == add);
        }
        let mut steps = base();
        steps.extend([step(add, &[2, 1]), step(Kind::Store(4, 4), &[0, 2])]);
        select(&mut steps, 26);
        assert!(steps[3].kind == add);
        let mut steps = base();
        let scalar = |reg| Kind::ScalarBinary(Alu::Add, S::Sgpr(Sgpr(reg)));
        steps[2] = step(scalar(12), &[0]);
        steps.push(step(scalar(13), &[2]));
        select(&mut steps, 26);
        assert!(steps[3].kind == scalar(13));
        steps[3] = step(scalar(12), &[2]);
        select(&mut steps, 26);
        assert!(matches!(
            steps[3].kind,
            Kind::Ternary(amd_isa::TernaryOp::Add3, _)
        ));
    }

    #[test]
    fn load_gap_respects_raw_war_waw_and_execution_boundaries() {
        let add = |dst, x, y| I::VAddU32 {
            dst: V(dst),
            lhs: X::Vgpr(V(x)),
            rhs: V(y),
        };
        let dependent = add(6, 4, 5);
        let independent = I::VTernary {
            op: amd_isa::TernaryOp::Add3,
            dst: V(12),
            src: [X::Vgpr(V(7)), X::from_u32(2), X::Vgpr(V(8))],
        };
        let mut code = vec![
            load(4, 1),
            vm(),
            dependent,
            add(9, 6, 3),
            independent,
            I::SEndpgm,
        ];
        defer_load_waits(&mut code, true);
        assert_eq!(
            code,
            [
                load(4, 1),
                independent,
                vm(),
                dependent,
                add(9, 6, 3),
                I::SEndpgm
            ]
        );
        for blocked in [
            add(9, 6, 3),
            add(5, 8, 7),
            add(6, 8, 7),
            add(9, 4, 3),
            add(4, 8, 7),
        ] {
            let mut code = vec![load(4, 1), vm(), dependent, blocked, I::SEndpgm];
            let original = code.clone();
            defer_load_waits(&mut code, true);
            assert_eq!(code, original);
        }
        for stop in [
            I::SBarrier,
            I::ExecMove {
                pair: SgprPair(22),
                restore: false,
            },
            I::VCmpEqU32 {
                lhs: X::from_u32(0),
                rhs: V(4),
            },
        ] {
            let mut code = vec![load(4, 1), vm(), dependent, stop, independent, I::SEndpgm];
            let original = code.clone();
            defer_load_waits(&mut code, true);
            assert_eq!(code, original);
        }
    }

    #[test]
    fn wait_follows_independent_work_and_precedes_consumers() {
        let alu = I::VAddU32 {
            dst: V(9),
            lhs: X::from_u32(4),
            rhs: V(1),
        };
        let mut code = vec![
            load(4, 1),
            vm(),
            alu,
            load(5, 9),
            vm(),
            mov(4, 0),
            I::SEndpgm,
        ];
        defer_load_waits(&mut code, true);
        assert_eq!(
            code,
            [load(4, 1), alu, load(5, 9), vm(), mov(4, 0), I::SEndpgm]
        );
        let pair = I::GlobalLoadU32x2 {
            dst: V(4),
            vaddr: V(0),
            saddr: SgprPair(6),
            offset: 0,
        };
        for dependent in [
            load(6, 5),
            load(5, 2),
            mov(5, 0),
            I::VMovB32 {
                dst: V(3),
                src: X::Vgpr(V(4)),
            },
            I::SBarrier,
            I::ExecMove {
                pair: SgprPair(22),
                restore: false,
            },
        ] {
            let mut code = vec![pair, vm(), dependent, vm(), I::SEndpgm];
            let original = code.clone();
            defer_load_waits(&mut code, true);
            assert_eq!(code, original);
        }
    }

    #[test]
    fn private_writes_require_distinct_slots_and_natural_pair_alignment() {
        use super::group_spill_store as append;
        use crate::hsaco::pointwise_width;
        let mut code = Vec::new();
        assert!(!append(&mut code, V(10), 0, 32));
        assert!(append(&mut code, V(11), 4, 32));
        assert!(
            matches!(code.as_slice(),[I::GlobalStoreU32x2{data:V(10),offset:0,..},wait] if *wait==vm())
        );
        assert_eq!(pointwise_width(&code[0], true), 1);
        assert_eq!(pointwise_width(&code[0], false), 2);
        for (addr, base, offset) in [(7, 20, 0), (8, 4, 0), (8, 20, 4), (8, 20, -8)] {
            let other = I::GlobalStoreU32x2 {
                vaddr: V(addr),
                saddr: SgprPair(base),
                offset,
                data: V(10),
            };
            assert_eq!(pointwise_width(&other, true), 2);
        }
        let mut overlap = code.clone();
        assert!(!append(&mut overlap, V(12), 4, 32));
        assert_eq!(overlap[1], vm());
        assert!(append(&mut code, V(12), 8, 32));
        assert!(append(&mut code, V(13), 12, 32));
        assert!(!append(&mut code, V(14), 16, 32));
        assert_eq!(code.iter().filter(|&&i| i == vm()).count(), 2);
        for (frame, first, lo, hi) in [
            (12, 0, 10, 11),
            (16, 4, 10, 11),
            (16, 0, 11, 12),
            (16, 0, 10, 13),
        ] {
            code.clear();
            assert!(!append(&mut code, V(lo), first, frame));
            assert!(append(&mut code, V(hi), first + 4, frame));
            assert_eq!(code.len(), 3);
            assert!(
                code[..2]
                    .iter()
                    .all(|i| matches!(i, I::GlobalStoreU32 { .. }))
            );
        }
        for off in [0, 2, 16, -4] {
            code.clear();
            append(&mut code, V(10), 0, 16);
            assert!(!append(&mut code, V(11), off, 16));
            assert_eq!(code[1], vm());
        }
        code.push(I::SBarrier);
        assert!(!append(&mut code, V(12), 8, 16));
    }

    #[test]
    fn masked_store_wait_requires_two_halves_of_the_same_span() {
        use crate::hazards::cooperative;
        use amd_isa::AmdArch;
        let pair = SgprPair(16);
        let sequence = |addr, offset| {
            [
                I::ExecMove {
                    pair,
                    restore: false,
                },
                I::VCmpLt {
                    mask: true,
                    lhs: X::from_u32(0),
                    rhs: V(2),
                    signed: false,
                },
                I::SNop { count: 4 },
                I::GlobalStoreU32 {
                    data: V(6),
                    vaddr: V(addr),
                    saddr: SgprPair(4),
                    offset,
                },
                vm(),
                I::ExecMove {
                    pair,
                    restore: true,
                },
            ]
        };
        for (addr, off, split) in [(3, 4, true), (3, 0, false), (3, 8, false), (5, 4, false)] {
            let mut code = sequence(3, 0).to_vec();
            code.extend(sequence(addr, off));
            super::super::opt::merge_guarded(&mut code, true);
            code.push(I::SEndpgm);
            assert!(cooperative(AmdArch::Cdna4, &code).is_ok());
            if split {
                assert_eq!(code.len(), 8);
                assert!(cooperative(AmdArch::Cdna3, &code).is_err());
                code.remove(5);
            } else {
                assert_eq!(code.len(), 9);
                code.remove(4);
            }
            assert!(cooperative(AmdArch::Cdna4, &code).is_err());
        }
    }

    #[test]
    fn grouped_reads_relocate_dword_branches_and_instruction_sync_indices() -> Result<(), String> {
        use crate::general::SyncScope;
        // Two eight-byte loads and two four-byte waits span six dwords.
        // Shift the branch itself too, to distinguish absolute and relative offsets.
        let mut code = vec![
            load(4, 1),
            vm(),
            load(5, 1),
            vm(),
            I::SBranchScc1(6),
            load(6, 1),
            vm(),
            load(7, 1),
            vm(),
            I::SBarrier,
            I::SBranchScc1(-8),
            I::SEndpgm,
        ];
        let mut sync = HashMap::from([(9, SyncScope::Uniform(3, 64))]);
        let saved = super::group_load_waits(&mut code, &[(4, 9), (10, 5)], &mut sync)?;
        assert_eq!(saved, 2);
        assert!(matches!(sync.get(&7), Some(SyncScope::Uniform(3, 64))));
        assert_eq!(
            code,
            [
                load(4, 1),
                load(5, 1),
                vm(),
                I::SBranchScc1(5),
                load(6, 1),
                load(7, 1),
                vm(),
                I::SBarrier,
                I::SBranchScc1(-7),
                I::SEndpgm
            ]
        );
        Ok(())
    }

    #[test]
    fn only_independent_masked_reads_share_the_final_drain() -> Result<(), String> {
        use crate::hazards::cooperative;
        use amd_isa::AmdArch;
        let pair = SgprPair(16);
        let sequence = |second| {
            vec![
                I::ExecMove {
                    pair,
                    restore: false,
                },
                I::VCmpLt {
                    mask: true,
                    lhs: X::from_u32(0),
                    rhs: V(2),
                    signed: false,
                },
                I::SNop { count: 4 },
                load(4, 1),
                vm(),
                second,
                vm(),
                I::ExecMove {
                    pair,
                    restore: true,
                },
                I::SEndpgm,
            ]
        };
        let mut code = sequence(load(5, 1));
        assert_eq!(
            super::group_load_waits(&mut code, &[], &mut HashMap::new())?,
            1
        );
        assert_eq!(&code[3..6], &[load(4, 1), load(5, 1), vm()]);
        assert!(cooperative(AmdArch::Cdna4, &code).is_ok());
        assert!(cooperative(AmdArch::Cdna3, &code).is_err());
        code.remove(5);
        assert!(cooperative(AmdArch::Cdna4, &code).is_err());
        for second in [
            load(4, 1),
            load(5, 4),
            I::GlobalLoadU32 {
                dst: V(5),
                vaddr: V(1),
                saddr: SgprPair(6),
                offset: 0,
            },
            I::GlobalStoreU32 {
                data: V(5),
                vaddr: V(1),
                saddr: SgprPair(4),
                offset: 0,
            },
        ] {
            let mut input = sequence(second);
            assert_eq!(
                super::group_load_waits(&mut input, &[], &mut HashMap::new())?,
                0
            );
            assert_eq!(input, sequence(second));
            input.remove(4);
            assert!(cooperative(AmdArch::Cdna4, &input).is_err());
        }
        Ok(())
    }

    #[test]
    fn drains_bound_outstanding_loads_and_preserve_indexed_sync() {
        let mut code = Vec::new();
        for r in 4..=8 {
            code.extend([load(r, 1), vm()]);
        }
        code.push(I::SEndpgm);
        let mut indexed = code.clone();
        defer_load_waits(&mut indexed, false);
        assert_eq!(indexed, code);
        defer_load_waits(&mut code, true);
        assert_eq!(
            code,
            [
                load(4, 1),
                load(5, 1),
                load(6, 1),
                load(7, 1),
                vm(),
                load(8, 1),
                vm(),
                I::SEndpgm
            ]
        );
    }

    #[test]
    fn exact_load_reuse_respects_writes_masks_widths_and_barriers() {
        let mut steps = [
            step(Kind::Thread, &[]),
            step(Kind::Literal(1), &[]),
            step(Kind::Load(4, 4), &[0]),
            step(Kind::Load(4, 4), &[0]),
            step(Kind::Load(4, 2), &[0]),
            step(Kind::Load(4, 4), &[0, 1]),
            step(Kind::Store(4, 4), &[0, 3]),
            step(Kind::Load(4, 4), &[0]),
            step(Kind::SharedSync, &[]),
            step(Kind::Load(4, 4), &[0]),
            step(Kind::Load(6, 4), &[0]),
            step(Kind::Store(4, 4), &[0, 9]),
            step(Kind::Load(6, 4), &[0]),
            step(Kind::Store(4, 4), &[0, 12]),
        ];
        reuse_loads(&mut steps);
        assert_eq!(steps[6].inputs, [0, 2]);
        for i in [4, 5, 7, 9, 10] {
            assert!(matches!(steps[i].kind, Kind::Load(..)));
        }
        assert_eq!(steps[13].inputs, [0, 10]);
    }

    #[test]
    fn parameter_quads_require_full_coverage_and_no_control_flow() {
        let make = || {
            (0..4)
                .flat_map(|i| {
                    [
                        step(Kind::Literal(i * 4), &[]),
                        step(Kind::Load(6, 4), &[i as usize * 2]),
                    ]
                })
                .collect::<Vec<_>>()
        };
        let mut valid = make();
        assert_eq!(
            scalar_params(&mut valid, 16),
            [I::SLoad128 {
                base: SgprPair(6),
                dst: SgprQuad(24),
                offset: 0
            }]
        );
        assert!(matches!(valid[7].kind, Kind::Scalar(27)));
        assert!(super::parameter_loads(&mut make(), 15, false).is_empty());
        let mut masked = make();
        masked[1].inputs.push(0);
        assert!(super::parameter_loads(&mut masked, 16, false).is_empty());
        let mut nested = make();
        nested.push(step(Kind::Repeat(2), &[]));
        assert!(scalar_params(&mut nested, 16).is_empty());
    }

    #[test]
    fn measurement_pairs_require_both_words_and_alignment() {
        let make = |offset| {
            [
                step(Kind::Literal(offset), &[]),
                step(Kind::LoadPair(6), &[0]),
                step(Kind::High, &[1]),
            ]
        };
        for (off, size) in [(0, 7), (4, 16), (8, 15)] {
            assert!(super::parameter_loads(&mut make(off), size, true).is_empty());
        }
        let mut partial = make(0);
        partial[1].inputs.push(0);
        assert!(super::parameter_loads(&mut partial, 8, true).is_empty());
        let mut valid = make(8);
        assert_eq!(
            super::parameter_loads(&mut valid, 16, true),
            [I::SLoad64 {
                dst: SgprPair(24),
                base: SgprPair(6),
                offset: 8
            }]
        );
        assert!(matches!(valid[1].kind, Kind::Scalar(24)));
        assert!(matches!(valid[2].kind, Kind::Scalar(25)));
    }

    #[test]
    fn uniform_parameters_preserve_operand_order_and_constant_bus() {
        use amd_isa::{ScalarSrc as S, Sgpr, TernaryOp};
        let mut steps = [
            step(Kind::Thread, &[]),
            step(Kind::Scalar(24), &[]),
            step(Kind::Scalar(25), &[]),
            step(Kind::Binary(Alu::Sub, false), &[0, 1]),
            step(Kind::Binary(Alu::Sub, false), &[1, 0]),
            step(Kind::Binary(Alu::Shl, false), &[0, 1]),
            step(Kind::Binary(Alu::Shl, false), &[1, 0]),
            step(Kind::Binary(Alu::Add, true), &[0, 1]),
            step(Kind::Ternary(TernaryOp::Add3, [None; 3]), &[1, 2, 1]),
        ];
        super::uniform_operands(&mut steps);
        for i in [3, 6, 7] {
            assert!(matches!(steps[i].kind, Kind::Binary(..)));
        }
        for i in [4, 5] {
            assert!(matches!(
                steps[i].kind,
                Kind::ScalarBinary(_, S::Sgpr(Sgpr(24)))
            ));
            assert_eq!(steps[i].inputs, [0]);
        }
        assert_eq!(steps[8].inputs, [2]);
        assert!(matches!(
            steps[8].kind,
            Kind::Ternary(_, [Some(S::Sgpr(Sgpr(24))), None, Some(S::Sgpr(Sgpr(24)))])
        ));
    }

    #[test]
    fn dispatch_operands_never_promote_counters_or_conditional_values() {
        let make = |n| {
            vec![
                step(Kind::Scalar(n), &[]),
                step(Kind::Thread, &[]),
                step(Kind::Binary(Alu::Sub, false), &[0, 1]),
            ]
        };
        for n in 0..24 {
            let mut steps = make(n);
            assert_eq!(
                super::dispatch_operands(&mut steps),
                matches!(n, 2 | 12..=16)
            );
        }
        for kind in [
            Kind::Guard(false),
            Kind::GuardLt(true),
            Kind::SkipIf,
            Kind::EndSkip,
            Kind::Repeat(2),
            Kind::Latch,
            Kind::PanelScale(false),
        ] {
            let mut steps = make(2);
            steps.push(step(kind, &[]));
            assert!(!super::dispatch_operands(&mut steps));
            assert!(matches!(steps[2].kind, Kind::Binary(Alu::Sub, false)));
        }
    }

    #[test]
    fn kernarg_quads_stop_at_the_spill_pointer() -> Result<(), String> {
        let code = program(&[])?;
        for (i, word) in code[..4].iter().enumerate() {
            assert_eq!(
                *word,
                I::SLoad128 {
                    dst: SgprQuad(4 + 4 * i as u8),
                    base: SgprPair(0),
                    offset: 16 * i as i32
                }
            );
        }
        assert!(matches!(
            code[4],
            I::SLoad64 {
                dst: SgprPair(20),
                offset: 64,
                ..
            }
        ));
        Ok(())
    }
}
