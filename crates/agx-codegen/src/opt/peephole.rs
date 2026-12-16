// SPDX-License-Identifier: MIT OR Apache-2.0
//! Peephole optimization, FMA fusion, copy propagation, constant folding, and dead code
//! elimination (DCE) on [`VProgram`].

use std::collections::BTreeMap;

use crate::mir::{VInst, VProgram, VReg, VSrc};

/// Floating-point optimization policy controlling whether rounding-altering transforms such as
/// FMA contraction are permitted.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum FpPolicy {
    /// Preserve exact declared KIR floating-point operations (disables FMA contraction).
    Strict,
    /// Strict with polynomial FP32 exp2 in the G13 region backend.
    StrictExp2,
    /// Permit IEEE-754 FMA contraction (`mul + add -> fma`, default for `-O2`).
    #[default]
    Contract,
    /// Permit FMA contraction and explicitly documented fast-math approximations.
    Fast,
}

impl FpPolicy {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Strict => "strict",
            Self::StrictExp2 => "strict-exp2",
            Self::Contract => "contract",
            Self::Fast => "fast",
        }
    }

    #[must_use]
    pub const fn allows_fma_contraction(self) -> bool {
        !matches!(self, Self::Strict | Self::StrictExp2)
    }
}

/// Statistics reported by [`run_peepholes`].
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct PeepholeStats {
    pub fmas_fused: usize,
    pub algebraic_simplifications: usize,
    pub copies_propagated: usize,
    pub dead_insts_removed: usize,
}

fn count_defs_and_uses(prog: &VProgram) -> (BTreeMap<VReg, usize>, BTreeMap<VReg, usize>) {
    let mut defs: BTreeMap<VReg, usize> = BTreeMap::new();
    let mut uses: BTreeMap<VReg, usize> = BTreeMap::new();
    let mut tmp = Vec::new();
    for block in &prog.blocks {
        for &inst in &block.insts {
            if let Some(d) = inst.def() {
                *defs.entry(d).or_insert(0) += 1;
            }
            tmp.clear();
            inst.uses(&mut tmp);
            for &u in &tmp {
                *uses.entry(u).or_insert(0) += 1;
            }
        }
        tmp.clear();
        block.term.uses(&mut tmp);
        for &u in &tmp {
            *uses.entry(u).or_insert(0) += 1;
        }
    }
    (defs, uses)
}

/// Runs algebraic simplification, policy-gated FMA fusion, copy propagation, and DCE to a fixed
/// point.
pub fn run_peepholes_with_policy(prog: &mut VProgram, fp_policy: FpPolicy) -> PeepholeStats {
    let mut stats = PeepholeStats::default();
    let allow_fma = fp_policy.allows_fma_contraction();

    for _round in 0..8 {
        let mut changed = false;

        // 1. Algebraic simplifications & constant folding.
        for block in &mut prog.blocks {
            for inst in &mut block.insts {
                let simplified = match *inst {
                    VInst::IAdd {
                        dst,
                        a,
                        b: VSrc::Imm16(0),
                    } => Some(VInst::Mov { dst, src: a }),
                    VInst::IAdd {
                        dst,
                        a: VSrc::Imm16(0),
                        b,
                    } => Some(VInst::Mov { dst, src: b }),
                    VInst::IAdd {
                        dst,
                        a: VSrc::Imm16(c1),
                        b: VSrc::Imm16(c2),
                    } => Some(VInst::MovImm32 {
                        dst,
                        imm: u32::from(c1).wrapping_add(u32::from(c2)),
                    }),
                    VInst::IShl { dst, a, shift: 0 } => Some(VInst::Mov {
                        dst,
                        src: VSrc::Reg(a),
                    }),
                    _ => None,
                };
                if let Some(new_inst) = simplified {
                    *inst = new_inst;
                    stats.algebraic_simplifications += 1;
                    changed = true;
                }
            }
        }

        // 2. FMA fusion: `FMul { dst: p, a, b }` + `FAdd { dst, a: p, b: c }` (single-use `p`),
        //    only when permitted by `fp_policy` (`Contract` or `Fast`).
        if allow_fma {
            let (defs, uses) = count_defs_and_uses(prog);
            for block in &mut prog.blocks {
                let mut i = 0usize;
                while i + 1 < block.insts.len() {
                    if let VInst::FMul { dst: p, a, b } = block.insts[i]
                        && defs.get(&p).copied().unwrap_or(0) == 1
                        && uses.get(&p).copied().unwrap_or(0) == 1
                    {
                        let fused = match block.insts[i + 1] {
                            VInst::FAdd { dst, a: fa, b: fb } if fa == p => {
                                Some(VInst::FFma { dst, a, b, c: fb })
                            }
                            VInst::FAdd { dst, a: fa, b: fb } if fb == p => {
                                Some(VInst::FFma { dst, a, b, c: fa })
                            }
                            _ => None,
                        };
                        if let Some(fma) = fused {
                            block.insts[i] = VInst::Nop;
                            block.insts[i + 1] = fma;
                            stats.fmas_fused += 1;
                            changed = true;
                            i += 2;
                            continue;
                        }
                    }
                    i += 1;
                }
            }
        }

        // 3. Single-def copy propagation: `Mov { dst, src: VSrc::Reg(src) }` where both `dst` and
        // `src` are single-def SSA values.
        let (defs, _uses) = count_defs_and_uses(prog);
        let mut copies: Vec<(VReg, VReg)> = Vec::new();
        for block in &prog.blocks {
            for &inst in &block.insts {
                if let VInst::Mov {
                    dst,
                    src: VSrc::Reg(src),
                } = inst
                    && dst != src
                    && defs.get(&dst).copied().unwrap_or(0) == 1
                    && defs.get(&src).copied().unwrap_or(0) == 1
                {
                    copies.push((dst, src));
                }
            }
        }
        for (from, to) in copies {
            let mut rewrote = false;
            for block in &mut prog.blocks {
                for inst in &mut block.insts {
                    let before = *inst;
                    inst.rewrite_use(from, to);
                    if *inst != before {
                        rewrote = true;
                    }
                }
                let before_t = block.term;
                block.term.rewrite_use(from, to);
                if block.term != before_t {
                    rewrote = true;
                }
            }
            if rewrote {
                stats.copies_propagated += 1;
                changed = true;
            }
        }

        // 4. Dead Code Elimination (DCE) + `Nop` removal.
        let (_defs, uses) = count_defs_and_uses(prog);
        for block in &mut prog.blocks {
            let before = block.insts.len();
            block.insts.retain(|&inst| {
                if matches!(inst, VInst::Nop) {
                    return false;
                }
                if inst.has_side_effect() {
                    return true;
                }
                match inst.def() {
                    Some(d) => uses.get(&d).copied().unwrap_or(0) > 0,
                    None => true,
                }
            });
            let removed = before - block.insts.len();
            if removed > 0 {
                stats.dead_insts_removed += removed;
                changed = true;
            }
        }

        if !changed {
            break;
        }
    }

    stats
}

/// Runs algebraic simplification, FMA contraction ([`FpPolicy::Contract`]), copy propagation, and
/// DCE to a fixed point.
pub fn run_peepholes(prog: &mut VProgram) -> PeepholeStats {
    run_peepholes_with_policy(prog, FpPolicy::Contract)
}
