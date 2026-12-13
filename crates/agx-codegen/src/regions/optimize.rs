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

pub(super) fn run(code: &mut Vec<I>, boundaries: &[(usize, u128)], level: OptLevel) -> OptReport {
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
    *code = out;
    report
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
    run(&mut code, &[], OptLevel::O0);
    assert_eq!(code, original);
    let stats = run(&mut code, &[], OptLevel::O2 { unroll_factor: 4 });
    assert_eq!(code.first(), original.first());
    assert_eq!(&code[code.len() - 2..], &original[5..]);
    assert_eq!(stats.peephole.dead_insts_removed, 1);
    assert_eq!(stats.regalloc.vregs_allocated, 3);
    assert_eq!(code[1], original[2]);
    assert_eq!(code[3], original[4]);
}
