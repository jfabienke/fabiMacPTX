//! Schedule only pure ALU windows. Mask, loop, memory, lane and scoreboard
//! operations remain hard boundaries. Register identities at both ends are ABI.
use super::{I, Reg, Src};
use crate::mir::{VBlock, VInst as V, VReg, VSrc, VTerm};
use crate::opt::{OptLevel, OptReport, SchedulePolicy};

fn v(r: Reg) -> VReg {
    VReg(u32::from(r.index))
}
fn src(s: Src) -> VSrc {
    match s {
        Src::Reg(r) => VSrc::Reg(v(r)),
        Src::Uniform(u) => VSrc::Uniform(u),
        Src::Imm16(i) => VSrc::Imm16(i),
    }
}
fn lift(i: I) -> Option<V> {
    Some(match i {
        I::MovImm32 { dst, imm } => V::MovImm32 { dst: v(dst), imm },
        I::Mov { dst, src: s } => V::Mov {
            dst: v(dst),
            src: src(s),
        },
        I::Word { op, dst, a, b, c } => V::Word {
            op,
            dst: v(dst),
            a: v(a),
            b: v(b),
            c: v(c),
        },
        I::IAdd { dst, a, b } => V::IAdd {
            dst: v(dst),
            a: src(a),
            b: src(b),
        },
        I::IMad { dst, a, b, c } => V::IMad {
            dst: v(dst),
            a: v(a),
            b: v(b),
            c: v(c),
        },
        I::FAdd { dst, a, b } => V::FAdd {
            dst: v(dst),
            a: v(a),
            b: v(b),
        },
        I::FMul { dst, a, b } => V::FMul {
            dst: v(dst),
            a: v(a),
            b: v(b),
        },
        I::FFma { dst, a, b, c } => V::FFma {
            dst: v(dst),
            a: v(a),
            b: v(b),
            c: v(c),
        },
        _ => return None,
    })
}

fn lower(inst: V, map: &[u8; 128]) -> I {
    let r = |x: VReg| Reg::r32(map[x.0 as usize]);
    let s = |x| match x {
        VSrc::Reg(x) => Src::Reg(r(x)),
        VSrc::Uniform(u) => Src::Uniform(u),
        VSrc::Imm16(i) => Src::Imm16(i),
    };
    match inst {
        V::MovImm32 { dst, imm } => I::MovImm32 { dst: r(dst), imm },
        V::Mov { dst, src } => I::Mov {
            dst: r(dst),
            src: s(src),
        },
        V::Word { op, dst, a, b, c } => I::Word {
            op,
            dst: r(dst),
            a: r(a),
            b: r(b),
            c: r(c),
        },
        V::IAdd { dst, a, b } => I::IAdd {
            dst: r(dst),
            a: s(a),
            b: s(b),
        },
        V::IMad { dst, a, b, c } => I::IMad {
            dst: r(dst),
            a: r(a),
            b: r(b),
            c: r(c),
        },
        V::FAdd { dst, a, b } => I::FAdd {
            dst: r(dst),
            a: r(a),
            b: r(b),
        },
        V::FMul { dst, a, b } => I::FMul {
            dst: r(dst),
            a: r(a),
            b: r(b),
        },
        V::FFma { dst, a, b, c } => I::FFma {
            dst: r(dst),
            a: r(a),
            b: r(b),
            c: r(c),
        },
        _ => unreachable!("only lifted ALU operations enter this pass"),
    }
}

fn bit(x: VReg) -> u128 {
    1 << x.0
}

// Restrict linear scan to scratch registers dead on both sides. Reading
// inputs before overwriting the destination also handles in-place updates.
fn allocate(block: &VBlock, mut free: u128, report: &mut OptReport, out: &mut Vec<I>) {
    let scratch = free;
    let mut used = Vec::new();
    let mut last = [0; 128];
    for (i, &inst) in block.insts.iter().enumerate() {
        used.clear();
        inst.uses(&mut used);
        for x in &used {
            last[x.0 as usize] = i;
        }
    }
    let mut map = std::array::from_fn(|i| i as u8);
    for (i, &inst) in block.insts.iter().enumerate() {
        used.clear();
        inst.uses(&mut used);
        for &x in &used {
            if scratch & bit(x) != 0 && last[x.0 as usize] == i {
                free |= 1 << map[x.0 as usize];
            }
        }
        let d = inst.def().expect("ALU destination");
        if scratch & bit(d) != 0 {
            let idx = d.0 as usize;
            debug_assert_ne!(free, 0);
            map[idx] = free.trailing_zeros() as u8;
            free &= !(1 << map[idx]);
        }
        out.push(lower(inst, &map));
        report.regalloc.vregs_allocated += 1;
    }
}

// Use the simulator's bit operations for integer constants. Never fold
// floating point through host arithmetic. Repeated immediates can share a
// register until the next write to either end of the copy.
fn simplify(block: &mut VBlock, report: &mut OptReport) {
    let mut constants = [None; 128];
    let mut aliases = [None; 128];
    let mut uses = Vec::new();
    for inst in &mut block.insts {
        uses.clear();
        inst.uses(&mut uses);
        for &r in &uses {
            if let Some(src) = aliases[r.0 as usize] {
                inst.rewrite_use(r, src);
                report.peephole.copies_propagated += 1;
            }
        }
        let dst = inst.def().expect("ALU destination");
        let index = dst.0 as usize;
        let val = |r: VReg| constants[r.0 as usize];
        let value = (|| -> Option<u32> {
            Some(match *inst {
                V::MovImm32 { imm, .. } => imm,
                V::Mov {
                    src: VSrc::Reg(r), ..
                } => val(r)?,
                V::IAdd {
                    a: VSrc::Reg(a),
                    b: VSrc::Reg(b),
                    ..
                } => val(a)?.wrapping_add(val(b)?),
                V::IMad { a, b, c, .. } => val(a)?.wrapping_mul(val(b)?).wrapping_add(val(c)?),
                V::Word { op, a, b, c, .. } => {
                    crate::sim::word_result(op, val(a)?, val(b)?, val(c)?)
                }
                _ => return None,
            })
        })();
        for alias in &mut aliases {
            if *alias == Some(dst) {
                *alias = None;
            }
        }
        aliases[index] = None;
        constants[index] = None;
        if let Some(imm) = value {
            let reduced = if let Some(source) = constants.iter().position(|&x| x == Some(imm)) {
                V::Mov {
                    dst,
                    src: VSrc::Reg(VReg(source as u32)),
                }
            } else {
                V::MovImm32 { dst, imm }
            };
            if *inst != reduced {
                report.peephole.algebraic_simplifications += 1;
                *inst = reduced;
            }
            constants[index] = Some(imm);
        }
        if let V::Mov {
            src: VSrc::Reg(src),
            ..
        } = *inst
            && dst != src
        {
            aliases[index] = Some(src);
        }
    }
}

pub(super) fn run(
    code: &mut Vec<I>,
    boundaries: &[(usize, u128)],
    level: OptLevel,
    allow_pipeline: bool,
) -> OptReport {
    let mut report = OptReport::default();
    let (schedule, dce) = match level {
        OptLevel::O0 => return report,
        OptLevel::O2 { .. } => (SchedulePolicy::CriticalPath, true),
        OptLevel::O3 { schedule, .. } => (schedule.unwrap_or_default(), true),
        OptLevel::Custom(t) => (t.schedule, t.peephole),
    };
    let mut out = Vec::with_capacity(code.len());
    let mut i = 0;
    let mut bounds = boundaries.iter().peekable();
    let mut uses = Vec::new();
    while i < code.len() {
        if lift(code[i]).is_none() {
            out.push(code[i]);
            i += 1;
            continue;
        }
        let mut block = VBlock {
            insts: Vec::new(),
            term: VTerm::Stop,
        };
        let start = i;
        while i - start < 48
            && let Some(v) = lift(code[i])
        {
            block.insts.push(v);
            i += 1;
        }
        // At arbitrary cuts assume every value escapes. At a KIR
        // instruction boundary the emitter knows which temporaries die.
        let mut end = None;
        while bounds.peek().is_some_and(|b| b.0 <= i) {
            end = bounds.next();
        }
        let live_out = if let Some(&(cut, mask)) = end
            && cut > start
        {
            i = cut;
            block.insts.truncate(cut - start);
            mask
        } else {
            u128::MAX
        };
        if dce {
            simplify(&mut block, &mut report);
        }
        let mut live = live_out;
        let mut written = 0;
        let mut multiple = 0;
        block.insts.reverse();
        block.insts.retain(|&inst| {
            let d = bit(inst.def().expect("ALU destination"));
            if dce && live & d == 0 {
                report.peephole.dead_insts_removed += 1;
                return false;
            }
            multiple |= written & d;
            written |= d;
            live &= !d;
            uses.clear();
            inst.uses(&mut uses);
            for &r in &uses {
                live |= bit(r);
            }
            true
        });
        block.insts.reverse();
        report.schedule.insts_reordered +=
            crate::opt::schedule::schedule_block(&mut block, schedule);
        report.schedule.blocks_scheduled += 1;
        allocate(
            &block,
            written & !(live | live_out | multiple),
            &mut report,
            &mut out,
        );
    }
    if cfg!(feature = "o3-indexed")
        && matches!(
            level,
            OptLevel::O3 {
                scoreboard: crate::ScoreboardPolicy::BatchSlotZero,
                ..
            }
        )
    {
        if cfg!(feature = "o3-pipeline") && allow_pipeline {
            pipeline_loads(&mut out);
        } else if cfg!(feature = "o3-stream") {
            group_loads(&mut out);
        } else {
            pair_loads(&mut out);
        }
    }
    *code = out;
    report
}

fn word_load(inst: I) -> Option<(Reg, Reg)> {
    if let I::DeviceLoad {
        dst,
        index,
        base,
        format: crate::MemFormat::U32,
        scoreboard: 0,
        ..
    } = inst
        && (base == crate::BaseAddr::RegPair(super::BASE.index)
            || matches!(base, crate::BaseAddr::UniformPair(_)))
        && dst.size == crate::RegSize::Bits32
        && index.size == crate::RegSize::Bits32
    {
        Some((dst, index))
    } else {
        None
    }
}

// Inside a straight-line region or uniform loop body, overlap two groups of loads.
// Wait only for slots touched by the current instruction. A non-ALU
// boundary (including a store, mask, fence or stop) drains both slots.
fn pipeline_loads(code: &mut Vec<I>) {
    let mut out = Vec::with_capacity(code.len());
    let mut pending = [0u128; 2];
    let mut messages = [0; 2];
    let mut slot = 0;
    let mut reads = Vec::new();
    let mut iter = code.iter().copied().peekable();
    while let Some(mut inst) = iter.next() {
        let load = match inst {
            I::DeviceLoad {
                dst,
                index,
                base,
                format: crate::MemFormat::U64,
                scoreboard: 0,
                ..
            } if cfg!(feature = "o3-pair")
                && dst.size == crate::RegSize::Bits64
                && index.size == crate::RegSize::Bits32
                && (base == crate::BaseAddr::RegPair(super::BASE.index)
                    || matches!(base, crate::BaseAddr::UniformPair(_))) =>
            {
                Some((3u128 << dst.index, index))
            }
            _ => word_load(inst).map(|(r, index)| (bit(v(r)), index)),
        }
        .filter(|_| iter.peek() == Some(&I::Wait { slot: 0 }));
        let touched = if let Some((dst, index)) = load {
            dst | bit(v(index)) | bit(v(super::BASE)) | bit(v(super::HIGH))
        } else if let I::Warp { dst, src, op } = inst
            && ((cfg!(feature = "o3-pair") && matches!(op, crate::isa::WarpOp::Xor(_)))
                || (cfg!(feature = "o3-tile") && matches!(op, crate::isa::WarpOp::Broadcast(_))))
        {
            bit(v(dst)) | bit(v(src))
        } else if let Some(alu) = lift(inst) {
            reads.clear();
            alu.uses(&mut reads);
            reads
                .iter()
                .copied()
                .chain(alu.def())
                .fold(0, |mask, r| mask | bit(r))
        } else {
            u128::MAX
        };
        for (i, busy) in pending.iter_mut().enumerate() {
            if *busy & touched != 0 {
                out.push(I::Wait { slot: i as u8 });
                *busy = 0;
                messages[i] = 0;
            }
        }
        if let Some((mask, _)) = load
            && let I::DeviceLoad {
                ref mut scoreboard, ..
            } = inst
        {
            iter.next(); // replace the emitter's immediate wait
            if messages[slot] == 8 {
                slot ^= 1;
            }
            if messages[slot] == 8 {
                out.push(I::Wait { slot: slot as u8 });
                pending[slot] = 0;
                messages[slot] = 0;
            }
            *scoreboard = slot as u8;
            pending[slot] |= mask;
            messages[slot] += 1;
        }
        out.push(inst);
    }
    debug_assert_eq!(pending, [0; 2]); // Stop is a hard boundary.
    *code = out;
}

// Batch independent loads, retaining the final drain at its original
// boundary. A second hardware slot can hold up to eight more loads.
fn group_loads(code: &mut Vec<I>) {
    let mut pending = 0u128;
    let mut last_wait = None;
    let mut remove = vec![false; code.len()];
    let mut second = vec![false; code.len()];
    let mut reads = Vec::new();
    for (i, &inst) in code.iter().enumerate() {
        if let Some((dst, index)) = word_load(inst)
            && code.get(i + 1) == Some(&I::Wait { slot: 0 })
        {
            let hazard = [dst, index, super::BASE, super::HIGH]
                .iter()
                .any(|r| pending & (1u128 << r.index) != 0);
            if let Some(wait) = last_wait
                && !hazard
                && pending.count_ones() < if cfg!(feature = "o3-wide") { 16 } else { 8 }
            {
                remove[wait] = true;
            } else {
                pending = 0;
            }
            second[i] = pending.count_ones() >= 8;
            pending |= 1u128 << dst.index;
            last_wait = Some(i + 1);
        } else if last_wait.is_some() && last_wait != Some(i) {
            if let Some(v) = lift(inst) {
                reads.clear();
                v.uses(&mut reads);
                if reads
                    .iter()
                    .copied()
                    .chain(v.def())
                    .all(|r| pending & bit(r) == 0)
                {
                    continue;
                }
            }
            last_wait = None;
            pending = 0;
        }
    }
    let mut write = 0;
    for read in 0..code.len() {
        if remove[read] {
            continue;
        }
        let mut inst = code[read];
        if second[read]
            && let I::DeviceLoad {
                ref mut scoreboard, ..
            } = inst
        {
            *scoreboard = 1;
        }
        code[write] = inst;
        write += 1;
        if matches!(inst, I::Wait { slot: 0 }) && read > 0 && second[read - 1] {
            code[write] = I::Wait { slot: 1 };
            write += 1;
        }
    }
    code.truncate(write);
}

// Region lowering materializes the next pointer in BASE/HIGH between
// word loads. Both loads may retire on the second wait if the pending
// result is neither consumed nor overwritten. Never cross a mask, fence,
// store, or even a third load. The final verifier also checks hazards.
fn pair_loads(code: &mut Vec<I>) {
    let mut read = 0;
    let mut write = 0;
    while read < code.len() {
        if let [
            I::DeviceLoad {
                dst: a,
                base: crate::BaseAddr::RegPair(base),
                format: crate::MemFormat::U32,
                scoreboard: 0,
                ..
            },
            I::Wait { slot: 0 },
            I::Mov {
                dst: super::BASE,
                src: Src::Reg(lo),
            },
            I::Mov {
                dst: super::HIGH,
                src: Src::Reg(hi),
            },
            I::DeviceLoad {
                dst: b,
                base: crate::BaseAddr::RegPair(next),
                index,
                format: crate::MemFormat::U32,
                scoreboard: 0,
                ..
            },
            I::Wait { slot: 0 },
            ..,
        ] = &code[read..]
            && *base == super::BASE.index
            && *next == *base
            && [*a, *b, *lo, *hi, *index]
                .iter()
                .all(|r| r.size == crate::RegSize::Bits32)
            && ![super::BASE, super::HIGH, *lo, *hi, *b, *index].contains(a)
        {
            code[write] = code[read];
            code.copy_within(read + 2..read + 6, write + 1);
            read += 6;
            write += 5;
        } else {
            code[write] = code[read];
            read += 1;
            write += 1;
        }
    }
    code.truncate(write);
}

#[test]
fn pipeline_waits_for_dependencies_and_preserves_the_other_slot() {
    let r = Reg::r32;
    let load = |dst, index, scoreboard| I::DeviceLoad {
        dst: r(dst),
        base: crate::BaseAddr::UniformPair(crate::UniformReg(0)),
        index: r(index),
        shift: 2,
        format: crate::MemFormat::U32,
        scoreboard,
    };
    let wait = |slot| I::Wait { slot };
    let mut code = Vec::new();
    for i in 10..26 {
        code.extend([load(i, 8, 0), wait(0)]);
    }
    let add = I::FAdd {
        dst: r(26),
        a: r(10),
        b: r(17),
    };
    code.extend([
        add,
        load(11, 12, 0),
        wait(0),
        load(14, 11, 0),
        wait(0),                            // address depends on the preceding load
        I::MovImm32 { dst: r(14), imm: 0 }, // clobber an in-flight result
        I::Stop,
    ]);
    pipeline_loads(&mut code);
    let loads: Vec<_> = (10..26).map(|i| load(i, 8, u8::from(i >= 18))).collect();
    assert_eq!(&code[..16], loads);
    assert_eq!(
        &code[16..],
        &[
            wait(0),
            add,
            load(11, 12, 0),
            wait(0),
            load(14, 11, 0),
            wait(0),
            I::MovImm32 { dst: r(14), imm: 0 },
            wait(1),
            I::Stop,
        ]
    );
}

#[test]
fn mask_boundaries_preserve_inputs_and_kill_dead_copies() {
    let a = Reg::r32(7);
    let b = Reg::r32(8);
    let mut code = vec![
        I::Mask {
            test: a,
            zero: false,
        },
        I::MovImm32 { dst: b, imm: 99 },
        I::Mov {
            dst: b,
            src: Src::Reg(a),
        },
        I::MovImm32 { dst: a, imm: 1 },
        I::IAdd {
            dst: b,
            a: Src::Reg(b),
            b: Src::Reg(a),
        },
        I::EndMask,
        I::Wait { slot: 0 },
    ];
    let original = code.clone();
    run(&mut code, &[], OptLevel::O0, false);
    assert_eq!(code, original);
    let stats = run(&mut code, &[], OptLevel::O2 { unroll_factor: 4 }, false);
    assert_eq!(code.first(), original.first());
    assert_eq!(&code[code.len() - 2..], &original[5..]);
    assert_eq!(stats.peephole.dead_insts_removed, 1);
    assert_eq!(stats.regalloc.vregs_allocated, 3);
    assert_eq!(code[1], original[2]);
    assert_eq!(code[3], original[4]);
}

#[test]
fn pair_only_independent_loads_with_an_immediate_final_wait() {
    let a = Reg::r32(10);
    let b = Reg::r32(11);
    let index = Reg::r32(12);
    let load = |dst, index| I::DeviceLoad {
        dst,
        base: crate::BaseAddr::RegPair(super::BASE.index),
        index,
        shift: 2,
        format: crate::MemFormat::U32,
        scoreboard: 0,
    };
    let wait = I::Wait { slot: 0 };
    let sequence = [
        load(a, index),
        wait,
        I::Mov {
            dst: super::BASE,
            src: Src::Reg(Reg::r32(8)),
        },
        I::Mov {
            dst: super::HIGH,
            src: Src::Reg(Reg::r32(9)),
        },
        load(b, index),
        wait,
    ];
    let mut code = sequence.repeat(3);
    pair_loads(&mut code);
    let mut paired = sequence.to_vec();
    paired.remove(1);
    assert_eq!(code, paired.repeat(3));
    for (pos, inst) in [
        (
            2,
            I::Mov {
                dst: super::BASE,
                src: Src::Reg(a),
            },
        ),
        (
            3,
            I::Mov {
                dst: super::HIGH,
                src: Src::Reg(a),
            },
        ),
        (3, I::EndMask),
        (4, load(b, a)),
        (4, load(a, index)),
        (5, I::Wait { slot: 1 }),
    ] {
        let mut original = sequence;
        original[pos] = inst;
        let mut code = original.to_vec();
        pair_loads(&mut code);
        assert_eq!(code, original);
    }
}
